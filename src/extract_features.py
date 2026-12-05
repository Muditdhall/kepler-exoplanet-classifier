from lightkurve import search_lightcurve
import pandas as pd

print("Downloading data....")

#download

search_result=search_lightcurve("Kepler-10", mission="Kepler")
lc=search_result[0].download()

#clean
lc=lc.remove_nans()
lc=lc.normalize()
lc=lc.flatten()

df=lc.to_pandas()

#keep only good quality data
good=df[df["quality"]==0].copy()

#smooth the flux
good["smooth_flux"]=good["flux"].rolling(window=201, center=True).mean()

#remove NaN values created by rolling()
good=good.dropna(subset=["smooth_flux"])
print("Rows after cleaning: ", len(good))

#calculate threshold using smoothed data
mean_flux=good["smooth_flux"].mean()
std_flux=good["smooth_flux"].std()

threshold=mean_flux -3*std_flux

#find candidates

candidates=good[good["smooth_flux"]<threshold]
print("Mean Flux :", mean_flux)
print("Std Dev   :", std_flux)
print("Threshold :", threshold)
print("Candidates Found :", len(candidates))

times=candidates.index.to_numpy()
fluxes=candidates["smooth_flux"].to_numpy()

#group nearby points to one event
events=[]
current_event=[0]

for i in range(1, len(times)):
    if times[i] -times[i-1]<0.15:
        current_event.append(i)
    else:
        events.append(current_event)
        current_event=[i]

events.append(current_event)

print("\nDetected Transit Candidates\n")

features=[]

for n, event in enumerate(events,1):

    event_times=times[event]
    event_fluxes=fluxes[event]
    start=event_times[0]
    end=event_times[-1]

    midpoint=(start+end)/2

    duration_days=end-start
    duration_hours=duration_days*24

    minimum_flux=event_fluxes.min()

    depth=1-minimum_flux

    features.append([
        n,
        midpoint,
        duration_hours,
        minimum_flux,
        depth,
        len(event)
    ])

feature_df=pd.DataFrame(
    features, 
    columns=[
        "Event", 
        "Mid Time", 
        "Duration (hours)",
        "Minimum Flux", 
        "Depth",
        "Points"
    ]
)

print(feature_df)