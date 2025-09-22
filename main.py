import streamlit as st
from environment import ProductEnvironment
from agent import MultiProductQLAgent
from utils import plot_rewards, plot_best_prices
import numpy as np
import pandas as pd

st.title("AI-Powered Multi-Product Dynamic Pricing")

num_products = st.slider("Number of products", 1, 5, 3)

product_data = {}
for i in range(num_products):
    st.subheader(f"Product {i+1}")
    price = st.number_input(f"Initial price P{i+1}", 100, 5000, 1000)
    cost = st.number_input(f"Cost per unit P{i+1}", 10, 1000, 20)
    demand = st.number_input(f"Base demand P{i+1}", 1000, 2_000_000, 100_000)
    elasticity = st.slider(f"Elasticity P{i+1}", -0.1, 0.0, -0.02)
    product_data[f"P{i+1}"] = {"price": price, "cost": cost, "demand": demand, "elasticity": elasticity}

if st.button("Run Simulation"):
    env = ProductEnvironment(product_data)
    agent = MultiProductQLAgent(product_data)
    agent.train(env, num_episodes=200)
    st.success("Simulation Completed!")

    st.subheader("Episode Rewards")
    st.line_chart(agent.episode_rewards)

    st.subheader("Best Prices per Product (last episode)")
    for p, price in agent.best_prices[-1].items():
        st.write(f"{p}: {price:.2f}")
