from lightkurve import search_lightcurve
import matplotlib.pyplot as plt

print("Searching for Kepler-10...")

search_result = search_lightcurve("Kepler-10", mission="Kepler")

lc= search_result[0].download()

lc=lc.remove_nans()
lc=lc.normalize()
lc-lc.flatten()
print(lc)

plt.figure(figsize=(12, 5))

lc.plot()

plt.title("Cleaned Light Curve of Kepler-10")
plt.xlabel("Time(Days)")
plt.ylabel("Normalized Flux")

plt.show()