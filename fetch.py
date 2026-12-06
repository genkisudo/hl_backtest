"""Pull and cache all data. Run once: python fetch.py"""
import yaml
import data
cfg = yaml.safe_load(open(data.ROOT / "config.yaml"))
c15 = data.load_candles_15m(cfg["data_start"], cfg["oos_end"])
print("candles", c15.shape, c15.ts.min(), c15.ts.max(), c15.coin.nunique(), "coins")
