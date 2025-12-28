import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose

print("Script started")

data = pd.read_csv("../data/web_traffic.csv")
data["date"] = pd.to_datetime(data["date"])
data.set_index("date", inplace=True)

data = data.asfreq("D")
data["visits"] = data["visits"].interpolate()

print("Data prepared")

additive = seasonal_decompose(data["visits"], model="additive", period=7)
multiplicative = seasonal_decompose(data["visits"], model="multiplicative", period=7)

additive.plot()
plt.savefig("../outputs/additive.png")
plt.close()

multiplicative.plot()
plt.savefig("../outputs/multiplicative.png")
plt.close()

print("Plots saved successfully")