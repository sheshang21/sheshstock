from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional, Dict
import yfinance as yf
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import asyncio
import json
from bs4 import BeautifulSoup
import requests
from scipy import stats
from statsmodels.regression.linear_model import OLS
from statsmodels.tools import add_constant
import warnings
warnings.filterwarnings('ignore')

app = FastAPI(title="Stock Analysis Platform")

# CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# WebSocket connections
active_connections: List[WebSocket] = []

# Models
class AnalyzeRequest(BaseModel):
    tickers: List[str]

# ===== HELPER FUNCTIONS =====

def calculate_rsi(prices, period=14):
    if len(prices) < period + 1:
        return 50
    deltas = np.diff(prices)
    gains = np.where(deltas > 0, deltas, 0)
    losses = np.where(deltas < 0, -deltas, 0)
    avg_gain = np.mean(gains[-period:])
    avg_loss = np.mean(losses[-period:])
    if avg_loss == 0:
        return 100
    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))

def calculate_macd(prices):
    if len(prices) < 26:
        return 0
    ema12 = calculate_ema(prices, 12)
    ema26 = calculate_ema(prices, 26)
    return ema12 - ema26

def calculate_ema(prices, period):
    multiplier = 2 / (period + 1)
    ema = np.mean(prices[:period])
    for price in prices[period:]:
        ema = (price - ema) * multiplier + ema
    return ema

def calculate_bb_position(prices, period=20):
    if len(prices) < period:
        return 50
    recent = prices[-period:]
    sma = np.mean(recent)
    std = np.std(recent)
    upper = sma + (2 * std)
    lower = sma - (2 * std)
    current = prices[-1]
    if upper == lower:
        return 50
    return max(0, min(100, ((current - lower) / (upper - lower)) * 100))

def calculate_volume_multiple(volumes):
    if len(volumes) < 20:
        return 1.0
    current = volumes[-1]
    avg20 = np.mean(volumes[-20:])
    return current / avg20 if avg20 > 0 else 1.0

def detect_trend(prices):
    if len(prices) < 5:
        return 'Sideways'
    recent = prices[-5:]
    ups = sum(1 for i in range(1, len(recent)) if recent[i] > recent[i-1])
    if ups >= 4:
        return 'Strong Uptrend'
    elif ups >= 3:
        return 'Uptrend'
    elif ups <= 1:
        return 'Downtrend'
    return 'Sideways'

# ===== PATTERN DETECTION =====

def detect_cup_and_handle(closes, highs, lows, lookback=60):
    if len(closes) < lookback:
        return False, 0
    
    recent = closes[-lookback:]
    max_idx = np.argmax(recent[:lookback//2])
    min_idx = np.argmax(recent[max_idx:max_idx+lookback//2]) + max_idx
    cup_depth = (recent[max_idx] - recent[min_idx]) / recent[max_idx]
    
    if 0.12 <= cup_depth <= 0.33:
        handle = recent[min_idx:]
        if len(handle) > 5:
            handle_high = np.max(handle[:len(handle)//2])
            handle_low = np.min(handle)
            handle_depth = (handle_high - handle_low) / handle_high
            if 0.05 <= handle_depth <= 0.15:
                confidence = 70 + (cup_depth * 50)
                return True, min(95, confidence)
    return False, 0

def detect_double_bottom(closes, lows, lookback=90):
    if len(closes) < lookback:
        return False, 0
    
    recent_lows = lows[-lookback:]
    recent_closes = closes[-lookback:]
    sorted_indices = np.argsort(recent_lows)
    
    if len(sorted_indices) < 2:
        return False, 0
    
    first_low_idx = sorted_indices[0]
    second_low_idx = sorted_indices[1]
    
    if abs(first_low_idx - second_low_idx) < 10:
        return False, 0
    
    low1 = recent_lows[first_low_idx]
    low2 = recent_lows[second_low_idx]
    
    if abs(low1 - low2) / low1 <= 0.03:
        peak_between = np.max(recent_closes[min(first_low_idx, second_low_idx):max(first_low_idx, second_low_idx)])
        current = recent_closes[-1]
        if current >= peak_between * 0.98:
            confidence = 75 + ((current - peak_between) / peak_between * 200)
            return True, min(95, confidence)
    return False, 0

def detect_patterns(closes, highs, lows, volumes):
    patterns = []
    
    # Cup & Handle
    is_cup, conf = detect_cup_and_handle(closes, highs, lows)
    if is_cup:
        patterns.append('Cup&Handle')
    
    # Double Bottom
    is_db, conf = detect_double_bottom(closes, lows)
    if is_db:
        patterns.append('DoubleBottom')
    
    # 52-Week Breakout
    if len(closes) >= 252:
        current = closes[-1]
        year_high = np.max(highs[-252:-5])
        if current >= year_high * 0.995:
            patterns.append('52W-Breakout')
    
    # VCP (simplified)
    if len(closes) >= 90:
        segments = []
        for i in range(4):
            start = i * 22
            end = (i + 1) * 22
            segment = closes[-90+start:-90+end] if end < 90 else closes[-90+start:]
            if len(segment) > 0:
                seg_high = np.max(segment)
                seg_low = np.min(segment)
                contraction = (seg_high - seg_low) / seg_high * 100
                segments.append(contraction)
        
        if len(segments) >= 3 and segments[-1] < segments[-2] < segments[-3]:
            patterns.append('VCP')
    
    return patterns

# ===== BETA CALCULATION =====

def calculate_beta_vs_nifty(stock_data):
    try:
        nifty = yf.Ticker("^NSEI")
        nifty_data = nifty.history(period="1y")
        
        if len(nifty_data) == 0:
            return None
        
        stock_returns = stock_data['Close'].pct_change().dropna()
        nifty_returns = nifty_data['Close'].pct_change().dropna()
        
        common_dates = stock_returns.index.intersection(nifty_returns.index)
        
        if len(common_dates) < 30:
            return None
        
        stock_returns = stock_returns.loc[common_dates]
        nifty_returns = nifty_returns.loc[common_dates]
        
        # Calculate beta using regression
        y = stock_returns.values
        X = add_constant(nifty_returns.values)
        model = OLS(y, X).fit()
        beta = model.params[1]
        
        # Calculate Sharpe & Alpha
        mean_ret = stock_returns.mean()
        std_ret = stock_returns.std()
        sharpe = (mean_ret / std_ret) * np.sqrt(252) if std_ret != 0 else 0
        
        mkt_return = nifty_returns.mean() * 252
        stock_annual_ret = mean_ret * 252
        rf_rate = 0.065  # 6.5% risk-free rate
        alpha = stock_annual_ret - (rf_rate + beta * (mkt_return - rf_rate))
        
        return {
            'beta': round(beta, 3),
            'sharpe': round(sharpe, 3),
            'alpha': round(alpha * 100, 2)  # Convert to percentage
        }
    except Exception as e:
        print(f"Beta calculation error: {e}")
        return None

# ===== STOCK ANALYSIS =====

def analyze_stock(ticker: str) -> Dict:
    try:
        # Add .NS for NSE stocks
        yf_ticker = ticker if ticker.endswith('.NS') else f"{ticker}.NS"
        stock = yf.Ticker(yf_ticker)
        hist = stock.history(period="1y")
        
        if hist.empty or len(hist) < 50:
            return None
        
        closes = hist['Close'].values
        highs = hist['High'].values
        lows = hist['Low'].values
        volumes = hist['Volume'].values
        
        price = closes[-1]
        prev_close = closes[-2] if len(closes) > 1 else price
        change = ((price - prev_close) / prev_close) * 100
        
        # Calculate indicators
        rsi = calculate_rsi(closes)
        macd = calculate_macd(closes)
        bb = calculate_bb_position(closes)
        vol = calculate_volume_multiple(volumes)
        trend = detect_trend(closes)
        
        # Detect patterns
        patterns = detect_patterns(closes, highs, lows, volumes)
        pattern_count = len(patterns)
        
        # Calculate beta & metrics
        beta_data = calculate_beta_vs_nifty(hist)
        beta = beta_data['beta'] if beta_data else 1.0
        sharpe = beta_data['sharpe'] if beta_data else 0
        alpha = beta_data['alpha'] if beta_data else 0
        
        # Scoring (0-100)
        score = 0
        
        # Patterns (35 pts)
        score += min(35, pattern_count * 12)
        
        # RSI (15 pts)
        if 58 <= rsi <= 65:
            score += 15
        elif 52 <= rsi <= 68 or 35 <= rsi <= 42:
            score += 12
        
        # MACD (15 pts)
        if macd > 10:
            score += 15
        elif macd > 5:
            score += 12
        elif macd > 0:
            score += 8
        
        # Volume (15 pts)
        if vol >= 3.0:
            score += 15
        elif vol >= 2.0:
            score += 12
        elif vol >= 1.5:
            score += 8
        
        # Trend (10 pts)
        if trend == 'Strong Uptrend':
            score += 10
        elif trend == 'Uptrend':
            score += 7
        
        # Daily Change (10 pts)
        if change >= 5:
            score += 10
        elif change >= 3:
            score += 8
        elif change >= 2:
            score += 5
        
        # Get sector
        info = stock.info
        sector = info.get('sector', 'Other')
        
        return {
            'ticker': ticker,
            'price': round(price, 2),
            'change': round(change, 2),
            'score': score,
            'rsi': round(rsi, 1),
            'macd': round(macd, 2),
            'bb': round(bb, 1),
            'vol': round(vol, 1),
            'trend': trend,
            'patterns': patterns,
            'pattern_count': pattern_count,
            'beta': beta,
            'sharpe': sharpe,
            'alpha': alpha,
            'sector': sector
        }
        
    except Exception as e:
        print(f"Error analyzing {ticker}: {e}")
        return None

# ===== NEWS SCRAPING =====

def scrape_nse_session():
    session = requests.Session()
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36',
        'Accept': 'application/json',
        'Referer': 'https://www.nseindia.com/'
    }
    session.headers.update(headers)
    try:
        session.get('https://www.nseindia.com', timeout=10)
    except:
        pass
    return session

def get_fii_dii_data(ticker: str):
    """Mock FII/DII data - replace with actual NSE API"""
    try:
        # In production, scrape from NSE
        dates = [(datetime.now() - timedelta(days=i)).strftime('%Y-%m-%d') for i in range(5)]
        return [
            {'date': d, 'fii': np.random.randint(-500, 1000), 'dii': np.random.randint(-300, 800), 'net': np.random.randint(-200, 1500)}
            for d in dates
        ]
    except:
        return []

def get_corporate_actions(ticker: str):
    """Scrape corporate actions"""
    try:
        stock = yf.Ticker(f"{ticker}.NS")
        actions = []
        
        # Dividends
        dividends = stock.dividends
        if len(dividends) > 0:
            latest_div = dividends.iloc[-1]
            actions.append({
                'type': 'dividend',
                'title': 'Dividend Declared',
                'date': dividends.index[-1].strftime('%Y-%m-%d'),
                'description': f'₹{latest_div:.2f} per share'
            })
        
        # Splits
        splits = stock.splits
        if len(splits) > 0:
            latest_split = splits.iloc[-1]
            actions.append({
                'type': 'split',
                'title': 'Stock Split',
                'date': splits.index[-1].strftime('%Y-%m-%d'),
                'description': f'{latest_split}:1 split'
            })
        
        return actions
    except:
        return []

def get_promoter_stake(ticker: str):
    """Mock promoter stake - replace with actual scraping"""
    try:
        # In production, scrape from Screener.in or NSE
        return {
            'current': round(np.random.uniform(45, 75), 2),
            'change': round(np.random.uniform(-2, 3), 2)
        }
    except:
        return None

def get_latest_news(ticker: str):
    """Fetch news from Yahoo Finance"""
    try:
        stock = yf.Ticker(f"{ticker}.NS")
        news = stock.news[:5]
        
        return [
            {
                'title': item.get('title', 'No title'),
                'link': item.get('link', '#'),
                'publisher': item.get('publisher', 'Yahoo Finance'),
                'date': datetime.fromtimestamp(item.get('providerPublishTime', 0)).strftime('%Y-%m-%d')
            }
            for item in news
        ]
    except:
        return []

# ===== API ENDPOINTS =====

@app.post("/analyze")
async def analyze_stocks(request: AnalyzeRequest):
    """Analyze multiple stocks"""
    results = []
    
    for ticker in request.tickers:
        result = analyze_stock(ticker)
        if result:
            results.append(result)
        await asyncio.sleep(0.2)  # Rate limiting
    
    return {"results": results}

@app.get("/news/{ticker}")
async def get_news(ticker: str):
    """Get news for a specific ticker"""
    return {
        "fii_dii": get_fii_dii_data(ticker),
        "corporate_actions": get_corporate_actions(ticker),
        "promoter_stake": get_promoter_stake(ticker),
        "news": get_latest_news(ticker)
    }

@app.websocket("/ws/prices")
async def websocket_prices(websocket: WebSocket):
    """WebSocket for real-time price updates"""
    await websocket.accept()
    active_connections.append(websocket)
    
    try:
        # Receive subscription
        data = await websocket.receive_text()
        subscription = json.loads(data)
        tickers = subscription.get('tickers', [])
        
        while True:
            # Fetch current prices
            updates = []
            for ticker in tickers:
                try:
                    yf_ticker = f"{ticker}.NS"
                    stock = yf.Ticker(yf_ticker)
                    hist = stock.history(period="2d")
                    if len(hist) >= 2:
                        current = hist['Close'].iloc[-1]
                        prev = hist['Close'].iloc[-2]
                        change = ((current - prev) / prev) * 100
                        updates.append({
                            'ticker': ticker,
                            'price': round(current, 2),
                            'change': round(change, 2)
                        })
                except:
                    pass
            
            # Send updates
            await websocket.send_json({
                'type': 'price_update',
                'data': updates
            })
            
            await asyncio.sleep(10)  # Update every 10 seconds
            
    except WebSocketDisconnect:
        active_connections.remove(websocket)

@app.get("/")
async def root():
    return {"message": "Stock Analysis Platform API"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)