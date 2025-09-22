import pandas as pd
from prophet import Prophet

def forecast_demand(csv_file, product_name, periods=30):
    """
    Forecast demand for a product using Prophet
    csv_file: CSV with columns date, product, sales
    """
    df = pd.read_csv(csv_file)
    df = df[df['product']==product_name][['date','sales']]
    df.columns = ['ds','y']
    df['ds'] = pd.to_datetime(df['ds'])
    
    model = Prophet()
    model.fit(df)
    future = model.make_future_dataframe(periods=periods)
    forecast = model.predict(future)
    return forecast[['ds','yhat']]
