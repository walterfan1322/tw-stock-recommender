import requests
import json

# Test TWSE
try:
    r = requests.get(
        "https://www.twse.com.tw/fund/TWT44U",
        params={"response": "json", "date": "20241001", "selectType": "ALL"},
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    print("TWSE status:", r.status_code)
    d = r.json()
    print("TWSE stat:", d.get("stat"))
    print("TWSE count:", len(d.get("data", [])))
    if d.get("data"):
        print("TWSE sample:", d["data"][0])
except Exception as e:
    print("TWSE Error:", e)

# Test TPEX
try:
    r2 = requests.get(
        "https://www.tpex.org.tw/web/stock/3insti/daily_trade/3itrade_hedge_result.php",
        params={"l": "zh-tw", "o": "json", "se": "EW", "t": "D", "d": "113/10/01"},
        timeout=20,
        headers={"User-Agent": "Mozilla/5.0"},
    )
    print("\nTPEX status:", r2.status_code)
    d2 = r2.json()
    print("TPEX total records:", d2.get("iTotalRecords"))
    if d2.get("aaData"):
        print("TPEX sample:", d2["aaData"][0])
except Exception as e:
    print("TPEX Error:", e)
