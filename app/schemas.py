from datetime import date

from pydantic import BaseModel


class EODPriceRow(BaseModel):
    trade_date: date
    symbol: str
    open: float
    high: float
    low: float
    close: float
    volume: float
    turnover: float
    adj_factor: float | None = None


class IndexPriceRow(BaseModel):
    trade_date: date
    index_code: str
    close: float


class FundamentalRow(BaseModel):
    symbol: str
    report_date: date
    announce_date: date
    roe: float | None = None
    eps: float | None = None
    revenue_yoy: float | None = None
