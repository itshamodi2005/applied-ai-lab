"""Chronological demand backtest on observed UCI bike rentals."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
from urllib.request import urlopen
from zipfile import ZipFile
import numpy as np
import pandas as pd
from portfolio.forecast import backtest, mae

SOURCE = "https://archive.ics.uci.edu/static/public/275/bike+sharing+dataset.zip"

def download(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with urlopen(SOURCE, timeout=60) as response:
        payload = response.read(2*1024*1024+1)
    if len(payload)>2*1024*1024:
        raise ValueError("Unexpected archive size")
    temp=path.with_suffix(".partial")
    temp.write_bytes(payload)
    temp.replace(path)

def load_series(path):
    with ZipFile(path) as archive:
        members=[n for n in archive.namelist() if PurePosixPath(n).name=="day.csv"]
        if len(members)!=1 or archive.getinfo(members[0]).file_size>2*1024*1024:
            raise ValueError("Expected bounded day.csv")
        with archive.open(members[0]) as stream:
            frame=pd.read_csv(stream,usecols=["dteday","cnt"])
    dates=pd.to_datetime(frame["dteday"],errors="raise")
    values=pd.to_numeric(frame["cnt"],errors="raise")
    series=pd.Series(values.to_numpy(dtype=float),index=pd.DatetimeIndex(dates),name="rentals").sort_index()
    if series.index.has_duplicates or not np.isfinite(series).all() or (series<0).any():
        raise ValueError("Invalid daily series")
    if not series.index.equals(pd.date_range(series.index[0],series.index[-1],freq="D")):
        raise ValueError("Missing daily observations")
    return series

def evaluate(series, holdout=84):
    # Fixed final 12 weeks; refit only on observations available at each origin.
    # No contemporaneous weather or component rental counts are used.
    result=backtest(series,holdout=holdout,horizon=7)
    errors=mae(result)
    errors["last_value"]=float(np.mean([
        abs(float(series.iloc[pos])-float(series.iloc[len(series)-holdout+(pos-(len(series)-holdout))//7*7-1]))
        for pos in range(len(series)-holdout,len(series))]))
    return {"days":len(series),"first_training_days":len(series)-holdout,"test_days":holdout,
            "first_test_date":str(result.index[0].date()),"last_test_date":str(result.index[-1].date()),
            "horizon":7,"mae_rentals":errors,
            "weekly_mae":[{"start":str(result.index[i].date()),**mae(result.iloc[i:i+7])}
                          for i in range(0,len(result),7)]}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive",type=Path,default=Path("data/bike.zip"))
    parser.add_argument("--download",action="store_true")
    parser.add_argument("--output",type=Path,default=Path("reports/bike.json"))
    args=parser.parse_args()
    if args.download and not args.archive.exists():
        download(args.archive)
    series=load_series(args.archive)
    if len(series)!=731:
        raise ValueError("Expected 731 days")
    result=evaluate(series)
    result["archive_sha256"]=hashlib.sha256(args.archive.read_bytes()).hexdigest()
    result["source_doi"]="10.24432/C5W894"
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,indent=2))

if __name__=="__main__":
    main()
