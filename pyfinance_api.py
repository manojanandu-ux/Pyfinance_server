from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
from datetime import datetime, timedelta
import yfinance as yf
import pandas as pd
import numpy as np
from enum import Enum
import requests
import time
from functools import wraps

app = FastAPI(
    title="PyFinance API",
    description="Financial data and analysis API",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Enums
class Period(str, Enum):
    ONE_DAY = "1d"
    FIVE_DAYS = "5d"
    ONE_MONTH = "1mo"
    THREE_MONTHS = "3mo"
    SIX_MONTHS = "6mo"
    ONE_YEAR = "1y"
    TWO_YEARS = "2y"
    FIVE_YEARS = "5y"
    TEN_YEARS = "10y"
    YTD = "ytd"
    MAX = "max"

class Interval(str, Enum):
    ONE_MIN = "1m"
    FIVE_MIN = "5m"
    FIFTEEN_MIN = "15m"
    THIRTY_MIN = "30m"
    ONE_HOUR = "1h"
    ONE_DAY = "1d"
    ONE_WEEK = "1wk"
    ONE_MONTH = "1mo"

# Pydantic models
class StockPrice(BaseModel):
    date: str
    open: float
    high: float
    low: float
    close: float
    volume: int
    adj_close: Optional[float] = None

class StockInfo(BaseModel):
    symbol: str
    name: str
    sector: Optional[str] = None
    industry: Optional[str] = None
    market_cap: Optional[float] = None
    pe_ratio: Optional[float] = None
    dividend_yield: Optional[float] = None
    fifty_two_week_high: Optional[float] = None
    fifty_two_week_low: Optional[float] = None
    current_price: Optional[float] = None

class PortfolioItem(BaseModel):
    symbol: str
    shares: float = Field(gt=0)
    purchase_price: Optional[float] = None

class PortfolioAnalysis(BaseModel):
    total_value: float
    total_cost: Optional[float] = None
    total_gain_loss: Optional[float] = None
    total_gain_loss_pct: Optional[float] = None
    holdings: List[dict]

class TechnicalIndicators(BaseModel):
    symbol: str
    sma_20: Optional[float] = None
    sma_50: Optional[float] = None
    sma_200: Optional[float] = None
    rsi: Optional[float] = None
    macd: Optional[float] = None
    signal: Optional[float] = None


# HTTP session and retry helpers for yfinance
session = requests.Session()
session.headers.update(
    {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/121.0.0.0 Safari/537.36"
        )
    }
)


def retry_on_failure(max_retries: int = 3, delay: int = 2):
    """Simple retry decorator with exponential backoff."""

    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:  # noqa: BLE001
                    last_exc = e
                    if attempt == max_retries - 1:
                        break
                    # exponential backoff: delay, 2*delay, 3*delay, ...
                    time.sleep(delay * (attempt + 1))
            raise last_exc

        return wrapper

    return decorator


@retry_on_failure()
def fetch_history(symbol: str, **kwargs):
    """Fetch price history with retries and custom User-Agent session."""
    ticker = yf.Ticker(symbol.upper(), session=session)
    return ticker.history(**kwargs)


@retry_on_failure()
def fetch_info(symbol: str) -> dict:
    """Fetch ticker info with retries and custom User-Agent session."""
    ticker = yf.Ticker(symbol.upper(), session=session)
    return ticker.info


# Helper functions
def calculate_sma(data: pd.Series, period: int) -> float:
    """Calculate Simple Moving Average"""
    if len(data) >= period:
        return data.tail(period).mean()
    return None

def calculate_rsi(data: pd.Series, period: int = 14) -> float:
    """Calculate Relative Strength Index"""
    if len(data) < period + 1:
        return None
    
    delta = data.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    return rsi.iloc[-1]

def calculate_macd(data: pd.Series) -> tuple:
    """Calculate MACD and Signal line"""
    if len(data) < 26:
        return None, None
    
    exp1 = data.ewm(span=12, adjust=False).mean()
    exp2 = data.ewm(span=26, adjust=False).mean()
    macd = exp1 - exp2
    signal = macd.ewm(span=9, adjust=False).mean()
    
    return macd.iloc[-1], signal.iloc[-1]

# Routes
@app.get("/")
async def root():
    """Welcome endpoint"""
    return {
        "message": "Welcome to PyFinance API",
        "docs": "/docs",
        "version": "1.0.0"
    }

@app.get("/stock/{symbol}/price", response_model=List[StockPrice])
async def get_stock_price(
    symbol: str,
    period: Period = Period.ONE_MONTH,
    interval: Interval = Interval.ONE_DAY
):
    """Get historical stock prices"""
    try:
        hist = fetch_history(symbol, period=period.value, interval=interval.value)
        
        if hist.empty:
            raise HTTPException(status_code=404, detail=f"No data found for symbol {symbol}")
        
        prices = []
        for date, row in hist.iterrows():
            prices.append(StockPrice(
                date=date.strftime("%Y-%m-%d %H:%M:%S"),
                open=round(row['Open'], 2),
                high=round(row['High'], 2),
                low=round(row['Low'], 2),
                close=round(row['Close'], 2),
                volume=int(row['Volume']),
                adj_close=round(row['Close'], 2)
            ))
        
        return prices
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stock/{symbol}/info", response_model=StockInfo)
async def get_stock_info(symbol: str):
    """Get stock company information"""
    try:
        info = fetch_info(symbol)
        
        return StockInfo(
            symbol=symbol.upper(),
            name=info.get('longName', 'N/A'),
            sector=info.get('sector'),
            industry=info.get('industry'),
            market_cap=info.get('marketCap'),
            pe_ratio=info.get('trailingPE'),
            dividend_yield=info.get('dividendYield'),
            fifty_two_week_high=info.get('fiftyTwoWeekHigh'),
            fifty_two_week_low=info.get('fiftyTwoWeekLow'),
            current_price=info.get('currentPrice')
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stock/{symbol}/indicators", response_model=TechnicalIndicators)
async def get_technical_indicators(symbol: str):
    """Get technical indicators for a stock"""
    try:
        hist = fetch_history(symbol, period="1y")
        
        if hist.empty:
            raise HTTPException(status_code=404, detail=f"No data found for symbol {symbol}")
        
        close_prices = hist['Close']
        
        sma_20 = calculate_sma(close_prices, 20)
        sma_50 = calculate_sma(close_prices, 50)
        sma_200 = calculate_sma(close_prices, 200)
        rsi = calculate_rsi(close_prices)
        macd, signal = calculate_macd(close_prices)
        
        return TechnicalIndicators(
            symbol=symbol.upper(),
            sma_20=round(sma_20, 2) if sma_20 else None,
            sma_50=round(sma_50, 2) if sma_50 else None,
            sma_200=round(sma_200, 2) if sma_200 else None,
            rsi=round(rsi, 2) if rsi else None,
            macd=round(macd, 2) if macd else None,
            signal=round(signal, 2) if signal else None
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/portfolio/analyze", response_model=PortfolioAnalysis)
async def analyze_portfolio(portfolio: List[PortfolioItem]):
    """Analyze a portfolio of stocks"""
    try:
        holdings = []
        total_value = 0
        total_cost = 0
        
        for item in portfolio:
            info = fetch_info(item.symbol)
            current_price = info.get('currentPrice')
            
            if not current_price:
                raise HTTPException(
                    status_code=404, 
                    detail=f"Could not fetch current price for {item.symbol}"
                )
            
            value = current_price * item.shares
            total_value += value
            
            holding = {
                "symbol": item.symbol.upper(),
                "shares": item.shares,
                "current_price": round(current_price, 2),
                "value": round(value, 2)
            }
            
            if item.purchase_price:
                cost = item.purchase_price * item.shares
                gain_loss = value - cost
                gain_loss_pct = (gain_loss / cost) * 100
                
                holding["purchase_price"] = round(item.purchase_price, 2)
                holding["cost"] = round(cost, 2)
                holding["gain_loss"] = round(gain_loss, 2)
                holding["gain_loss_pct"] = round(gain_loss_pct, 2)
                
                total_cost += cost
            
            holdings.append(holding)
        
        result = PortfolioAnalysis(
            total_value=round(total_value, 2),
            holdings=holdings
        )
        
        if total_cost > 0:
            result.total_cost = round(total_cost, 2)
            result.total_gain_loss = round(total_value - total_cost, 2)
            result.total_gain_loss_pct = round(((total_value - total_cost) / total_cost) * 100, 2)
        
        return result
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stock/{symbol}/dividend")
async def get_dividends(symbol: str):
    """Get dividend history"""
    try:
        stock = yf.Ticker(symbol.upper(), session=session)
        dividends = stock.dividends
        
        if dividends.empty:
            return {"symbol": symbol.upper(), "dividends": [], "message": "No dividend data available"}
        
        div_data = []
        for date, amount in dividends.items():
            div_data.append({
                "date": date.strftime("%Y-%m-%d"),
                "amount": round(amount, 2)
            })
        
        return {
            "symbol": symbol.upper(),
            "dividends": div_data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/compare")
async def compare_stocks(
    symbols: str = Query(..., description="Comma-separated stock symbols"),
    period: Period = Period.ONE_YEAR
):
    """Compare multiple stocks"""
    try:
        symbol_list = [s.strip().upper() for s in symbols.split(",")]
        
        if len(symbol_list) > 10:
            raise HTTPException(status_code=400, detail="Maximum 10 symbols allowed")
        
        comparison = []
        
        for symbol in symbol_list:
            hist = fetch_history(symbol, period=period.value)
            info = fetch_info(symbol)
            
            if not hist.empty:
                start_price = hist['Close'].iloc[0]
                end_price = hist['Close'].iloc[-1]
                return_pct = ((end_price - start_price) / start_price) * 100
                
                comparison.append({
                    "symbol": symbol,
                    "name": info.get('longName', 'N/A'),
                    "start_price": round(start_price, 2),
                    "end_price": round(end_price, 2),
                    "return_pct": round(return_pct, 2),
                    "current_price": info.get('currentPrice'),
                    "market_cap": info.get('marketCap')
                })
        
        return {"period": period.value, "comparison": comparison}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
# Add these Pydantic models after your existing models

class FinancialStatement(BaseModel):
    symbol: str
    period_type: str  # "annual" or "quarterly"
    data: dict

class RevenueData(BaseModel):
    symbol: str
    period_type: str
    total_revenue: dict
    cost_of_revenue: Optional[dict] = None
    gross_profit: Optional[dict] = None

# Add these routes after your existing routes

@app.get("/stock/{symbol}/financials")
async def get_financials(
    symbol: str,
    statement_type: str = Query("income", description="income, balance, or cashflow"),
    period: str = Query("annual", description="annual or quarterly")
):
    """Get financial statements (income, balance sheet, or cash flow)"""
    try:
        stock = yf.Ticker(symbol.upper(), session=session)
        
        if period == "quarterly":
            if statement_type == "income":
                data = stock.quarterly_financials
            elif statement_type == "balance":
                data = stock.quarterly_balance_sheet
            elif statement_type == "cashflow":
                data = stock.quarterly_cashflow
            else:
                raise HTTPException(status_code=400, detail="Invalid statement_type")
        else:  # annual
            if statement_type == "income":
                data = stock.financials
            elif statement_type == "balance":
                data = stock.balance_sheet
            elif statement_type == "cashflow":
                data = stock.cashflow
            else:
                raise HTTPException(status_code=400, detail="Invalid statement_type")
        
        if data.empty:
            raise HTTPException(status_code=404, detail=f"No financial data found for {symbol}")
        
        # Convert to JSON-friendly format
        result = {}
        for index in data.index:
            row_data = {}
            for col in data.columns:
                value = data.loc[index, col]
                if pd.notna(value):
                    row_data[col.strftime("%Y-%m-%d")] = float(value)
            result[str(index)] = row_data
        
        return FinancialStatement(
            symbol=symbol.upper(),
            period_type=period,
            data=result
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stock/{symbol}/revenue", response_model=RevenueData)
async def get_revenue(
    symbol: str,
    period: str = Query("annual", description="annual or quarterly")
):
    """Get revenue data specifically"""
    try:
        stock = yf.Ticker(symbol.upper(), session=session)
        
        if period == "quarterly":
            financials = stock.quarterly_financials
        else:
            financials = stock.financials
        
        if financials.empty:
            raise HTTPException(status_code=404, detail=f"No revenue data found for {symbol}")
        
        # Extract revenue-related rows
        revenue_rows = ['Total Revenue', 'Cost Of Revenue', 'Gross Profit']
        result = {
            "total_revenue": {},
            "cost_of_revenue": {},
            "gross_profit": {}
        }
        
        for row_name in revenue_rows:
            if row_name in financials.index:
                row_data = {}
                for col in financials.columns:
                    value = financials.loc[row_name, col]
                    if pd.notna(value):
                        row_data[col.strftime("%Y-%m-%d")] = float(value)
                
                if row_name == 'Total Revenue':
                    result["total_revenue"] = row_data
                elif row_name == 'Cost Of Revenue':
                    result["cost_of_revenue"] = row_data
                elif row_name == 'Gross Profit':
                    result["gross_profit"] = row_data
        
        return RevenueData(
            symbol=symbol.upper(),
            period_type=period,
            total_revenue=result["total_revenue"],
            cost_of_revenue=result["cost_of_revenue"] if result["cost_of_revenue"] else None,
            gross_profit=result["gross_profit"] if result["gross_profit"] else None
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stock/{symbol}/revenue/latest")
async def get_latest_revenue(symbol: str):
    """Get the most recent revenue figure"""
    try:
        info = fetch_info(symbol)
        
        total_revenue = info.get('totalRevenue')
        revenue_per_share = info.get('revenuePerShare')
        
        if not total_revenue:
            raise HTTPException(status_code=404, detail=f"No revenue data found for {symbol}")
        
        return {
            "symbol": symbol.upper(),
            "total_revenue": total_revenue,
            "revenue_per_share": revenue_per_share,
            "currency": info.get('currency', 'USD')
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    import uvicorn
    import os
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run(app, host="0.0.0.0", port=port)