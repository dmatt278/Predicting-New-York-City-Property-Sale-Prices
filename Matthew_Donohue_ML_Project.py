#Matthew Donohue Housing project for Machine Learning
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score
import  sklearn.model_selection
from sklearn.decomposition import PCA
from sklearn.model_selection import KFold
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset



def download_and_clean():
    queens = pd.read_excel('rollingsales_queens.xlsx', skiprows=4)
    staten_island = pd.read_excel('rollingsales_statenisland.xlsx', skiprows=4)
    manhattan = pd.read_excel('rollingsales_manhattan.xlsx', skiprows=4)
    bronx = pd.read_excel('rollingsales_bronx.xlsx', skiprows=4)
    brooklyn = pd.read_excel('rollingsales_brooklyn.xlsx', skiprows=4)

    df = pd.concat([queens, staten_island, manhattan, bronx, brooklyn])
    df['SALE DATE'] = pd.to_datetime(df['SALE DATE'], errors='coerce')

    #Drop identifier columns
    drop_these = [
        'EASEMENT',
        'ADDRESS',
        'APARTMENT NUMBER',
        'BLOCK',
        'LOT',
        'ZIP CODE'
    ]
    df = df.drop(columns=drop_these, errors='ignore')

    #Converting text format to numeric format where possible
    numeric_cols = [
        'RESIDENTIAL UNITS',
        'COMMERCIAL UNITS',
        'TOTAL UNITS',
        'LAND SQUARE FEET',
        'GROSS SQUARE FEET',
        'YEAR BUILT',
        'SALE PRICE'
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    #Replace placeholder zeros with NaN in numeric columns where 0 represents missing data
    cols_zero_means_missing = [
        'SALE PRICE',
        'GROSS SQUARE FEET',
        'LAND SQUARE FEET',
        'YEAR BUILT',
    ]
    df[cols_zero_means_missing] = df[cols_zero_means_missing].replace(0, np.nan)

    #Drop rows without sale price, missing sales price and $0 sales taken out. 33% of data removed
    df = df.dropna(subset=['SALE PRICE'])

    #Log transformation of sale price
    df['SALE PRICE'] = np.log(df['SALE PRICE'])

    #Removing sales price outliers via IQR
    q1 = df['SALE PRICE'].quantile(0.25)
    q3 = df['SALE PRICE'].quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 2.5 * iqr
    upper = q3 + 2.5 * iqr

    df = df[(df['SALE PRICE'] >= lower) & (df['SALE PRICE'] <= upper)]
    
    #Keep newer houses, %0.03 dropped
    df = df[(df['YEAR BUILT'].isna()) | (df['YEAR BUILT'] > 1800)]

    #Fill missing numeric values
    for col in df.select_dtypes(include=['number']).columns:
        df[col] = df[col].fillna(df[col].median())

    #Fill missing categorical values
    for col in df.select_dtypes(include=['object']).columns:
        df[col] = df[col].fillna('Missing')

    #Convert SALE DATE into numeric columns
    df['SALE YEAR'] = df['SALE DATE'].dt.year
    df['SALE MONTH'] = df['SALE DATE'].dt.month
    df = df.drop(columns=['SALE DATE'])

    #One hot encoding categorical variables
    df = pd.get_dummies(df, drop_first=True)

    #Convert all columns to float for compatibility with sklearn and PyTorch
    df = df.astype(float)

    #Fill any remaining missing values. Safety net
    df = df.fillna(df.median(numeric_only=True))

    return df


def data_analysis(df):
    #Sale price distribution (log scale)
    plt.hist(df['SALE PRICE'], bins=50)
    plt.title('Sale Price Distribution (Log Scale)')
    plt.savefig('price_distribution.png', dpi=150)
    plt.show()

    #Missing values
    print("Missing value percentages:")
    print(df.isna().mean().sort_values(ascending=False))

    #Borough comparison
    df.boxplot(column='SALE PRICE', by='BOROUGH')
    plt.title('Sale Price by Borough')
    plt.suptitle('')
    plt.show()

    #Square footage relationship
    plt.scatter(df['GROSS SQUARE FEET'], df['SALE PRICE'], alpha=0.2)
    plt.xlabel('Gross Square Feet')
    plt.ylabel('Sale Price')
    plt.title('Sale Price vs Gross Square Feet')
    plt.show()

    #Correlation matrix
    numeric_df = df.select_dtypes(include=np.number)
    corr_matrix = numeric_df.corr()

    plt.imshow(corr_matrix, cmap='coolwarm')
    plt.colorbar()
    plt.title('Correlation Matrix')
    plt.show()


def baseline_linear_regression(X, y, model_name="Linear Regression"):
    nfold = 10
    kf = sklearn.model_selection.KFold(
        n_splits=nfold,
        shuffle=True,
        random_state=42
        )
    
    mse_list = []
    r2_list = []
    rss_list = []

    for tr_index, ts_index in kf.split(X):
        X_tr = X.iloc[tr_index]
        X_ts = X.iloc[ts_index]
        y_tr = y.iloc[tr_index]
        y_ts = y.iloc[ts_index]

        scaler = StandardScaler()
        y_scaler = StandardScaler()

        X_tr_scaled = scaler.fit_transform(X_tr)
        X_ts_scaled = scaler.transform(X_ts)
        y_tr_scaled = y_scaler.fit_transform(y_tr.values.reshape(-1, 1)).ravel()

        model = LinearRegression()
        model.fit(X_tr_scaled, y_tr_scaled)

        y_pred_scaled = model.predict(X_ts_scaled)
        y_pred = y_scaler.inverse_transform(y_pred_scaled.reshape(-1, 1)).ravel()

        mse = mean_squared_error(y_ts, y_pred)
        mse_list.append(mse)
        r2_list.append(r2_score(y_ts, y_pred))
        rss_list.append(mse * len(y_ts))

    mse = np.mean(mse_list)
    r2 = np.mean(r2_list)
    rss = np.sum(rss_list)

    print(f"{model_name}\nMSE: {mse}\nR^2: {r2}\nRSS: {rss}")

    return mse, r2, rss

def lasso_regression(df):
    X = df.loc[:, df.columns != 'SALE PRICE']
    y = df['SALE PRICE']

    #Create a k-fold cross validation object
    nfold = 10
    kf = sklearn.model_selection.KFold(
        n_splits=nfold,
        shuffle=True,
        random_state=42
        )

    #Regularization values to test
    nalpha = 50
    alphas = np.logspace(-3,1,nalpha)

    rsq = np.zeros((nalpha, nfold))

    for fold_index, split_indexes in enumerate(kf.split(X)):

        #Get train/test data for fold
        Itr, Its = split_indexes
        X_tr = X.iloc[Itr, :]
        y_tr = y.iloc[Itr]
        X_ts = X.iloc[Its, :]
        y_ts = y.iloc[Its]

        #Remove constant columns
        X_tr = X_tr.loc[:, X_tr.std() != 0]
        X_ts = X_ts[X_tr.columns]

        #Scale data
        scaler1 = StandardScaler()
        scaler2 = StandardScaler()
        Xtr1 = scaler1.fit_transform(X_tr)
        Xts1 = scaler1.transform(X_ts)
        ytr1 = scaler2.fit_transform(y_tr.values.reshape(-1, 1)).ravel()

        for index_a, a in enumerate(alphas):

            #Fit on the training data
            model = Lasso(alpha=a, max_iter=10000)
            model.fit(Xtr1, ytr1)

            #Score on the test data
            yhat_scaled = model.predict(Xts1)
            yhat = scaler2.inverse_transform(yhat_scaled.reshape(-1, 1)).ravel()

            rsq[index_a, fold_index] = r2_score(y_ts, yhat)

    #Computing mean and SE
    rsq_lasso_mean = np.mean(rsq, axis=1)
    rsq_lasso_se = np.std(rsq, axis=1) / np.sqrt(nfold - 1)

    #Get alpha normal
    alpha_normal_index = np.argmax(rsq_lasso_mean)
    alpha_normal = alphas[alpha_normal_index]

    #Alpha with normal rule
    best_r2 = rsq_lasso_mean[alpha_normal_index]
    best_se = rsq_lasso_se[alpha_normal_index]

    #One SE rule
    one_se_threshold = best_r2 - best_se
    valid_indices = np.where(rsq_lasso_mean >= one_se_threshold)[0]

    #Alpha with one SE rule
    alpha_one_se = alphas[valid_indices[-1]]
    best_r2  = rsq_lasso_mean[valid_indices[-1]]

    #Fit final LASSO model using optimal alpha (one-SE rule)
    final_model = Lasso(alpha=alpha_one_se, max_iter=10000, tol=0.001)

    #Drop constant columns before fitting final model
    X_final = X.loc[:, X.std() != 0]

    #Scale full dataset before fitting final model
    X_scaler = StandardScaler()
    y_scaler = StandardScaler()

    X_scaled = X_scaler.fit_transform(X_final)
    y_scaled = y_scaler.fit_transform(y.values.reshape(-1, 1)).ravel()

    #Fit the model and get the columns lasso selected
    final_model.fit(X_scaled, y_scaled)
    selected_features = X_final.columns[final_model.coef_ != 0]

    return selected_features, alpha_one_se


def final_regressor_from_lasso(df, selected_features):
    X = df[selected_features]
    y = df['SALE PRICE']

    nfold = 10
    kf = KFold(n_splits=nfold, shuffle=True, random_state=42)

    mse_list = []
    r2_list = []
    rss_list = []

    for Itr, Its in kf.split(X):
        #Get train/test data
        X_tr = X.iloc[Itr]
        X_ts = X.iloc[Its]
        y_tr = y.iloc[Itr]
        y_ts = y.iloc[Its]

        #Scale x and y
        scaler = StandardScaler()
        X_tr_scaled = scaler.fit_transform(X_tr)
        X_ts_scaled = scaler.transform(X_ts)

        y_scaler = StandardScaler()
        y_tr_scaled = y_scaler.fit_transform(
            y_tr.values.reshape(-1, 1)
        ).ravel()

        model = LinearRegression()
        model.fit(X_tr_scaled, y_tr_scaled)

        #Predict scaled y
        y_pred_scaled = model.predict(X_ts_scaled)

        #Predict
        y_pred = y_scaler.inverse_transform(
            y_pred_scaled.reshape(-1, 1)
        ).ravel()

        mse = mean_squared_error(y_ts, y_pred)
        r2 = r2_score(y_ts, y_pred)
        rss = mse * len(y_ts)

        mse_list.append(mse)
        r2_list.append(r2)
        rss_list.append(rss)

    mean_mse = np.mean(mse_list)
    mean_r2 = np.mean(r2_list)
    total_rss = np.sum(rss_list)

    return mean_mse, mean_r2, total_rss


def feature_analysis(df, alpha_one_se):
    X = df.loc[:, df.columns != 'SALE PRICE']
    y = df['SALE PRICE']
    X = X.loc[:, X.std() != 0]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    scaler_y = StandardScaler()
    y_scaled = scaler_y.fit_transform(y.values.reshape(-1,1)).ravel()

    model = Lasso(alpha=alpha_one_se, max_iter=10000)
    model.fit(X_scaled, y_scaled)

    coefs = pd.Series(model.coef_, index=X.columns)
    top = coefs.abs().sort_values(ascending=False).head(15)

    top.plot(kind='bar')
    plt.title('Top 15 Features by LASSO Coefficient Magnitude')
    plt.ylabel('Absolute Coefficient Value')
    plt.tight_layout()
    plt.savefig('lasso_features.png', dpi=150)
    plt.show()

    return top


def do_pca(df):
    X = df.loc[:, df.columns != 'SALE PRICE']
    y = df['SALE PRICE']

    nfold = 10
    kf = KFold(
        n_splits=nfold,
          shuffle=True,
          random_state=42
          )


    #Final CV using chosen number of components
    mse_list = []
    r2_list = []
    rss_list = []

    components_list = []

    for index_tr, index_ts in kf.split(X):
        X_tr = X.iloc[index_tr]
        X_ts = X.iloc[index_ts]
        y_tr = y.iloc[index_tr]
        y_ts = y.iloc[index_ts]

        #Remove constant columns using training fold only
        X_tr = X_tr.loc[:, X_tr.std() != 0]
        X_ts = X_ts[X_tr.columns]

        #Scale
        X_scaler = StandardScaler()
        Xtr_scaled = X_scaler.fit_transform(X_tr)
        Xts_scaled = X_scaler.transform(X_ts)

        y_scaler = StandardScaler()
        ytr_scaled = y_scaler.fit_transform(
            y_tr.values.reshape(-1,1)
        ).ravel()

        #Pca keeping 95% variance
        pca = PCA(n_components=0.95)
        Z_tr = pca.fit_transform(Xtr_scaled)
        Z_ts = pca.transform(Xts_scaled)

        components_list.append(pca.n_components_)

        #Linear regression
        model = LinearRegression()
        model.fit(Z_tr, ytr_scaled)

        #Predict
        yhat_scaled = model.predict(Z_ts)
        yhat = y_scaler.inverse_transform(
            yhat_scaled.reshape(-1, 1)).ravel()

        mse = mean_squared_error(y_ts, yhat)
        r2 = r2_score(y_ts, yhat)
        rss = mse * len(y_ts)

        mse_list.append(mse)
        r2_list.append(r2)
        rss_list.append(rss)

    mse = np.mean(mse_list)
    r2 = np.mean(r2_list)
    rss = np.sum(rss_list)

    print("Average PCA components selected:", np.mean(components_list))

    return mse, r2, rss


class HousingNet(nn.Module):
    def __init__(self, nin, nh):
        super(HousingNet, self).__init__()
        self.fc1 = nn.Linear(nin, nh)
        self.dropout = nn.Dropout(0.3)
        self.fc2 = nn.Linear(nh, 1)

    def forward(self, x):         
        x = torch.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def neural_network_regression(X, y):
    
    torch.manual_seed(42)
    np.random.seed(42)

    hidden_sizes = [128, 256]
    learning_rates = [0.001, 0.0005]

    best_r2 = -np.inf
    best_results = None

    epochs = 100
    batch_size = 512

    nfold = 10
    kf = KFold(n_splits=nfold, shuffle=True, random_state=42)

    for nh in hidden_sizes:
        for lr in learning_rates:

            fold_mse = []
            fold_r2 = []
            fold_rss = []

            for fold_index, (train_index, test_index) in enumerate(kf.split(X)):
                #Get X and y train/test data
                X_train = X.iloc[train_index, :]
                X_test = X.iloc[test_index, :]

                y_train = y.iloc[train_index]
                y_test = y.iloc[test_index]

                #Scale X
                scalerX = StandardScaler()
                X_train_scaled = scalerX.fit_transform(X_train)
                X_test_scaled = scalerX.transform(X_test)

                #Scale y
                scalerY = StandardScaler()
                y_train_scaled = scalerY.fit_transform(
                    y_train.values.reshape(-1, 1)
                )

                #Convert to tensors
                X_train_tensor = torch.tensor(X_train_scaled, dtype=torch.float32)
                y_train_tensor = torch.tensor(y_train_scaled, dtype=torch.float32)
                X_test_tensor = torch.tensor(X_test_scaled, dtype=torch.float32)
                #y_test_tensor = torch.tensor(y_test_scaled, dtype=torch.float32)

                #Create DataLoader for mini-batches
                train_dataset = TensorDataset(X_train_tensor, y_train_tensor)

                train_loader = DataLoader(
                    train_dataset,
                    batch_size=batch_size,
                    shuffle=True
                )

                model = HousingNet(X_train_tensor.shape[1], nh)
                criterion = nn.MSELoss()
                optimizer = torch.optim.Adam(model.parameters(),lr=lr)

                for epoch in range(epochs):
                    model.train()

                    for data, target in train_loader:
                        optimizer.zero_grad()
                        output = model(data)
                        loss = criterion(output, target)
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                        optimizer.step()

                model.eval()
                with torch.no_grad():
                    y_pred_scaled = model(X_test_tensor).numpy().ravel()
                    
                #Inverse-transform predictions
                y_pred = scalerY.inverse_transform(
                    y_pred_scaled.reshape(-1, 1)).ravel()

                mse = mean_squared_error(y_test, y_pred)
                r2 = r2_score(y_test, y_pred)
                rss = mse * len(y_test)

                fold_mse.append(mse)
                fold_r2.append(r2)
                fold_rss.append(rss)

            avg_mse = np.mean(fold_mse)
            avg_r2 = np.mean(fold_r2)
            total_rss = np.sum(fold_rss)

            if avg_r2 > best_r2:
                best_r2 = avg_r2
                best_results = {
                    "hidden_units": nh,
                    "learning_rate": lr,
                    "mse": avg_mse,
                    "r2": avg_r2,
                    "rss": total_rss
                }

    return best_results["mse"], best_results["r2"], best_results["rss"]


def add_result(results, model_name, mse, r2, rss):
    results.append({
        "Model": model_name,
        "MSE": mse,
        "R2": r2,
        "RSS": rss
    })


def main():
    results = []
    ###Week 1:
    #Dataset download + cleaning
    df = download_and_clean()

    print(df.shape)

    X = df.loc[:, df.columns != 'SALE PRICE']
    y = df['SALE PRICE']

    #Exploratory data analysis (EDA)
    data_analysis(df)

    #Baseline linear regression implementation
    mse, r2, rss = baseline_linear_regression(
        X, y, "Baseline Linear Regression"
    )
    add_result(results, "Baseline Linear Regression", mse, r2, rss)
    
    ###Week 2
    #implement Lasso regression

    selected_features, alpha_one_se = lasso_regression(df)
    mse, r2, rss = final_regressor_from_lasso(df, selected_features)
    add_result(results, "LASSO Features + Linear Regression", mse, r2, rss)

    #Perform feature analysis
    top_features = feature_analysis(df, alpha_one_se)
    print("\nTop LASSO Features:")
    print(top_features)

    #PCA + Linear Regression
    mse, r2, rss = do_pca(df)
    add_result(results, "PCA + Linear Regression", mse, r2, rss)

    ###Week 3
    #Implement single-hidden-layer neural network in PyTorch
    #Perform hyperparameter tuning
    #Compare model performance across approaches

    mse, r2, rss = neural_network_regression(X, y)
    add_result(results, "Neural Network", mse, r2, rss)

    ##Week 4
    #Finalize evaluation results
    #Generate tables and visualizations
    #Prepare IEEE-format report
    results_df = pd.DataFrame(results)

    print("\nFinal Model Comparison:")
    print(results_df)

    results_df.plot(x='Model', y='R2', kind='bar', legend=False)
    plt.title('Model R² Comparison')
    plt.ylabel('R²')
    plt.xticks(rotation=15, ha='right')
    plt.tight_layout()
    plt.savefig('model_comparison.png', dpi=150)
    plt.show()


if __name__ == "__main__":
    main()
