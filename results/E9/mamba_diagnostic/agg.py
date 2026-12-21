from pathlib import Path
import pandas as pd
d=pd.read_csv(Path(__file__).with_name("results.csv")); print(len(d), d.image.nunique())
print(d.drop(columns="image").groupby(["mode","var"]).mean().round(4).T.to_string())
p=d[d["mode"]=="self"].pivot(index="image",columns="var",values="dice100"); b=d[(d["mode"]=="self")&(d["var"]=="Z")].set_index("image").base
g=p.sub(b,axis=0); print("gain mean",g.mean().round(2).to_dict()); print("se",g.sem().round(2).to_dict()); print("Z>mamba on",(p.Z>p.mamba).sum(),"mamba_ln>mamba",(p.mamba_ln>p.mamba).sum())
