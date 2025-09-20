#%%
import pandas as pd
import os

#%%
def get_period(hour):
    if 6 <= hour < 12:
        return 1
    elif 12 <= hour < 18:
        return 2
    else:
        return 0

#%%
col = ["EID", "AbsT", "RelT", "NID", "Temp", 
       "RelH", "L1", "L2", "Occ", "Act", "Door", "Win"]

#%%
paths = [
    ('Room-Climate-Datasets/datasets-location_A/','A', 1, 1),
    ('Room-Climate-Datasets/datasets-location_B/','B', 2, 1),
    ('Room-Climate-Datasets/datasets-location_C/','C', 2, 1)
]

#%%
dfs = []

for path, dataset, windows, doors in paths:
    arquivos = [f for f in os.listdir(path) if f.endswith('.csv')]
    for arquivo in arquivos:
        df_temp = pd.read_csv(f'{path}{arquivo}', names=col)
        dfs.append(df_temp)
        df_temp['Dataset'] = dataset
        df_temp['Qtd_Windows'] = windows
        df_temp['Qtd_Door'] = doors

df = pd.concat(dfs, ignore_index=True)

#%%
df['DateTime'] = pd.to_datetime(df["AbsT"], unit="ms")
df['Hour'] = df['DateTime'].dt.hour

df['TimeOfDay'] = df["DateTime"].dt.hour.apply(get_period)

df.head()

# %%
df.to_parquet('all_locations_ML.parquet', index=Fase)