import plotly.express as px

def plot_rewards(rewards):
    fig = px.line(y=rewards, title="Episode Rewards", labels={"y":"Reward", "index":"Episode"})
    fig.show()

def plot_best_prices(best_prices):
    import pandas as pd
    df = pd.DataFrame(best_prices)
    fig = px.line(df, title="Best Prices per Episode")
    fig.show()
