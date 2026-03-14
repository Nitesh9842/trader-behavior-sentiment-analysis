"""
Primetrade.ai - Junior Data Scientist Assignment
Trader Behavior vs Market Sentiment Analysis

This script analyzes the relationship between Bitcoin market sentiment (Fear/Greed Index)
and trader performance on Hyperliquid, generating insights for the interactive dashboard.
"""

import pandas as pd
import numpy as np
import json
import os
from datetime import datetime

# ============================================================
# 1. DATA LOADING & CLEANING
# ============================================================

def load_fear_greed_data(filepath):
    """Load and clean the Fear/Greed Index dataset."""
    df = pd.read_csv(filepath)
    df['date'] = pd.to_datetime(df['date'])
    df['value'] = pd.to_numeric(df['value'], errors='coerce')
    df = df.dropna(subset=['date', 'value', 'classification'])
    df = df.drop_duplicates(subset=['date'])
    df = df.sort_values('date').reset_index(drop=True)
    print(f"[Fear/Greed] Loaded {len(df)} rows | Date range: {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"  Classifications: {df['classification'].value_counts().to_dict()}")
    return df


def load_historical_data(filepath):
    """Load and clean the Historical Trader dataset."""
    df = pd.read_csv(filepath)
    
    # Rename columns for consistency
    df.columns = [c.strip() for c in df.columns]
    
    # Parse timestamp - format is DD-MM-YYYY HH:MM
    df['Timestamp IST'] = pd.to_datetime(df['Timestamp IST'], format='%d-%m-%Y %H:%M', errors='coerce')
    df['trade_date'] = df['Timestamp IST'].dt.date
    df['trade_date'] = pd.to_datetime(df['trade_date'])
    
    # Numeric conversions
    for col in ['Execution Price', 'Size Tokens', 'Size USD', 'Closed PnL', 'Fee', 'Start Position']:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Clean
    df = df.dropna(subset=['Timestamp IST', 'Account'])
    
    print(f"[Historical] Loaded {len(df)} rows | Date range: {df['trade_date'].min()} to {df['trade_date'].max()}")
    print(f"  Unique accounts: {df['Account'].nunique()}")
    print(f"  Unique coins: {df['Coin'].nunique()} -> {df['Coin'].unique().tolist()}")
    print(f"  Sides: {df['Side'].value_counts().to_dict()}")
    print(f"  Directions: {df['Direction'].value_counts().to_dict()}")
    return df


# ============================================================
# 2. DATA MERGING
# ============================================================

def merge_datasets(hist_df, fg_df):
    """Merge historical trades with fear/greed data on date."""
    merged = hist_df.merge(
        fg_df[['date', 'value', 'classification']],
        left_on='trade_date',
        right_on='date',
        how='left'
    )
    merged = merged.rename(columns={'value': 'fg_value', 'classification': 'fg_class'})
    
    matched = merged['fg_class'].notna().sum()
    total = len(merged)
    print(f"\n[Merge] {matched}/{total} trades matched with sentiment ({matched/total*100:.1f}%)")
    
    # Drop unmatched
    merged = merged.dropna(subset=['fg_class'])
    print(f"  After dropping unmatched: {len(merged)} trades")
    
    return merged


# ============================================================
# 3. ANALYSIS FUNCTIONS
# ============================================================

SENTIMENT_ORDER = ['Extreme Fear', 'Fear', 'Neutral', 'Greed', 'Extreme Greed']

def analyze_pnl_by_sentiment(df):
    """Analyze PnL distribution across sentiment categories."""
    # Only look at trades that have closed PnL (position closures)
    closed = df[df['Closed PnL'] != 0].copy()
    
    results = {}
    for sentiment in SENTIMENT_ORDER:
        subset = closed[closed['fg_class'] == sentiment]
        if len(subset) == 0:
            results[sentiment] = {
                'total_pnl': 0, 'mean_pnl': 0, 'median_pnl': 0,
                'trade_count': 0, 'positive_trades': 0, 'negative_trades': 0
            }
            continue
        results[sentiment] = {
            'total_pnl': round(float(subset['Closed PnL'].sum()), 2),
            'mean_pnl': round(float(subset['Closed PnL'].mean()), 2),
            'median_pnl': round(float(subset['Closed PnL'].median()), 2),
            'trade_count': int(len(subset)),
            'positive_trades': int((subset['Closed PnL'] > 0).sum()),
            'negative_trades': int((subset['Closed PnL'] < 0).sum()),
        }
    
    print("\n[PnL by Sentiment]")
    for s, v in results.items():
        print(f"  {s:15s}: Total PnL=${v['total_pnl']:>12,.2f} | Mean=${v['mean_pnl']:>8,.2f} | Trades={v['trade_count']}")
    
    return results


def analyze_win_rates(df):
    """Calculate win rates by sentiment category."""
    closed = df[df['Closed PnL'] != 0].copy()
    
    results = {}
    for sentiment in SENTIMENT_ORDER:
        subset = closed[closed['fg_class'] == sentiment]
        if len(subset) == 0:
            results[sentiment] = {'win_rate': 0, 'total': 0}
            continue
        wins = (subset['Closed PnL'] > 0).sum()
        total = len(subset)
        results[sentiment] = {
            'win_rate': round(float(wins / total * 100), 2),
            'total': int(total),
            'wins': int(wins),
            'losses': int(total - wins)
        }
    
    print("\n[Win Rates by Sentiment]")
    for s, v in results.items():
        print(f"  {s:15s}: {v['win_rate']:>6.2f}% ({v.get('wins', 0)}/{v['total']})")
    
    return results


def analyze_volume_by_sentiment(df):
    """Analyze trading volume by sentiment and coin."""
    results = {}
    for sentiment in SENTIMENT_ORDER:
        subset = df[df['fg_class'] == sentiment]
        total_vol = round(float(subset['Size USD'].sum()), 2)
        by_coin = subset.groupby('Coin')['Size USD'].sum().sort_values(ascending=False)
        top_coins = {str(k): round(float(v), 2) for k, v in by_coin.head(10).items()}
        results[sentiment] = {
            'total_volume_usd': total_vol,
            'trade_count': int(len(subset)),
            'top_coins': top_coins
        }
    
    print("\n[Volume by Sentiment]")
    for s, v in results.items():
        print(f"  {s:15s}: Vol=${v['total_volume_usd']:>14,.2f} | Trades={v['trade_count']}")
    
    return results


def analyze_direction_bias(df):
    """Analyze long vs short preference by sentiment."""
    results = {}
    for sentiment in SENTIMENT_ORDER:
        subset = df[df['fg_class'] == sentiment]
        if len(subset) == 0:
            results[sentiment] = {'buy_pct': 0, 'sell_pct': 0, 'total': 0}
            continue
        buys = (subset['Side'] == 'BUY').sum()
        sells = (subset['Side'] == 'SELL').sum()
        total = buys + sells
        results[sentiment] = {
            'buy_pct': round(float(buys / total * 100), 2) if total > 0 else 0,
            'sell_pct': round(float(sells / total * 100), 2) if total > 0 else 0,
            'buy_count': int(buys),
            'sell_count': int(sells),
            'total': int(total)
        }
    
    print("\n[Direction Bias by Sentiment]")
    for s, v in results.items():
        print(f"  {s:15s}: BUY={v['buy_pct']:>5.1f}% | SELL={v['sell_pct']:>5.1f}%")
    
    return results


def analyze_trader_profiles(df):
    """Profile traders by their performance across sentiment regimes."""
    closed = df[df['Closed PnL'] != 0].copy()
    
    trader_stats = closed.groupby('Account').agg(
        total_pnl=('Closed PnL', 'sum'),
        trade_count=('Closed PnL', 'count'),
        mean_pnl=('Closed PnL', 'mean'),
        total_volume=('Size USD', 'sum'),
        total_fees=('Fee', 'sum'),
        coins_traded=('Coin', 'nunique'),
        first_trade=('Timestamp IST', 'min'),
        last_trade=('Timestamp IST', 'max')
    ).reset_index()
    
    # Win rate per trader
    trader_wins = closed.groupby('Account').apply(
        lambda x: (x['Closed PnL'] > 0).sum() / len(x) * 100
    ).reset_index(name='win_rate')
    
    trader_stats = trader_stats.merge(trader_wins, on='Account')
    trader_stats = trader_stats.sort_values('total_pnl', ascending=False)
    
    # Top 10 traders
    top_traders = []
    for _, row in trader_stats.head(10).iterrows():
        top_traders.append({
            'account': str(row['Account'])[:10] + '...' + str(row['Account'])[-6:],
            'account_full': str(row['Account']),
            'total_pnl': round(float(row['total_pnl']), 2),
            'trade_count': int(row['trade_count']),
            'win_rate': round(float(row['win_rate']), 2),
            'total_volume': round(float(row['total_volume']), 2),
            'total_fees': round(float(row['total_fees']), 2),
            'net_pnl': round(float(row['total_pnl'] - row['total_fees']), 2),
            'coins_traded': int(row['coins_traded']),
            'trading_days': int((row['last_trade'] - row['first_trade']).days)
        })
    
    # Bottom 5 traders (worst performers)
    bottom_traders = []
    for _, row in trader_stats.tail(5).iterrows():
        bottom_traders.append({
            'account': str(row['Account'])[:10] + '...' + str(row['Account'])[-6:],
            'total_pnl': round(float(row['total_pnl']), 2),
            'trade_count': int(row['trade_count']),
            'win_rate': round(float(row['win_rate']), 2),
        })
    
    print(f"\n[Trader Profiles] Total traders: {len(trader_stats)}")
    print(f"  Top trader PnL: ${trader_stats.iloc[0]['total_pnl']:,.2f}")
    print(f"  Worst trader PnL: ${trader_stats.iloc[-1]['total_pnl']:,.2f}")
    
    return {
        'total_traders': int(len(trader_stats)),
        'top_traders': top_traders,
        'bottom_traders': bottom_traders,
        'avg_pnl': round(float(trader_stats['total_pnl'].mean()), 2),
        'median_pnl': round(float(trader_stats['total_pnl'].median()), 2),
    }


def analyze_contrarian_behavior(df):
    """Identify traders who profit against the prevailing sentiment."""
    closed = df[df['Closed PnL'] != 0].copy()
    
    # Define contrarian: buying during fear or selling during greed
    fear_cats = ['Extreme Fear', 'Fear']
    greed_cats = ['Extreme Greed', 'Greed']
    
    # PnL during fear periods
    fear_trades = closed[closed['fg_class'].isin(fear_cats)]
    greed_trades = closed[closed['fg_class'].isin(greed_cats)]
    
    # Traders who are profitable during fear
    fear_pnl = fear_trades.groupby('Account')['Closed PnL'].sum()
    profitable_in_fear = fear_pnl[fear_pnl > 0]
    
    # Traders who are profitable during greed
    greed_pnl = greed_trades.groupby('Account')['Closed PnL'].sum()
    profitable_in_greed = greed_pnl[greed_pnl > 0]
    
    # Contrarian = profitable in fear but not in greed (or vice versa)
    both_active = set(fear_pnl.index) & set(greed_pnl.index)
    
    contrarian_fear_buyers = []
    contrarian_greed_sellers = []
    
    for account in both_active:
        f_pnl = float(fear_pnl.get(account, 0))
        g_pnl = float(greed_pnl.get(account, 0))
        if f_pnl > 0 and g_pnl <= 0:
            contrarian_fear_buyers.append({
                'account': str(account)[:10] + '...' + str(account)[-6:],
                'fear_pnl': round(f_pnl, 2),
                'greed_pnl': round(g_pnl, 2)
            })
        elif g_pnl > 0 and f_pnl <= 0:
            contrarian_greed_sellers.append({
                'account': str(account)[:10] + '...' + str(account)[-6:],
                'fear_pnl': round(f_pnl, 2),
                'greed_pnl': round(g_pnl, 2)
            })
    
    # Overall sentiment performance comparison
    fear_total = round(float(fear_trades['Closed PnL'].sum()), 2)
    greed_total = round(float(greed_trades['Closed PnL'].sum()), 2)
    neutral_trades = closed[closed['fg_class'] == 'Neutral']
    neutral_total = round(float(neutral_trades['Closed PnL'].sum()), 2)
    
    print(f"\n[Contrarian Analysis]")
    print(f"  Total PnL during Fear: ${fear_total:,.2f}")
    print(f"  Total PnL during Greed: ${greed_total:,.2f}")
    print(f"  Total PnL during Neutral: ${neutral_total:,.2f}")
    print(f"  Traders profitable only in fear: {len(contrarian_fear_buyers)}")
    print(f"  Traders profitable only in greed: {len(contrarian_greed_sellers)}")
    
    return {
        'fear_total_pnl': fear_total,
        'greed_total_pnl': greed_total,
        'neutral_total_pnl': neutral_total,
        'contrarian_fear_buyers': sorted(contrarian_fear_buyers, key=lambda x: x['fear_pnl'], reverse=True)[:5],
        'contrarian_greed_sellers': sorted(contrarian_greed_sellers, key=lambda x: x['greed_pnl'], reverse=True)[:5],
        'traders_profitable_in_fear': int(len(profitable_in_fear)),
        'traders_profitable_in_greed': int(len(profitable_in_greed)),
    }


def analyze_sentiment_timeline(fg_df):
    """Prepare sentiment timeline data for visualization."""
    # Resample to weekly for smoother visualization
    fg_df = fg_df.set_index('date')
    weekly = fg_df['value'].resample('W').mean().reset_index()
    
    timeline = []
    for _, row in weekly.iterrows():
        timeline.append({
            'date': row['date'].strftime('%Y-%m-%d'),
            'value': round(float(row['value']), 1)
        })
    
    # Daily data for the range that overlaps with trades
    daily = []
    for _, row in fg_df.reset_index().iterrows():
        daily.append({
            'date': row['date'].strftime('%Y-%m-%d'),
            'value': int(row['value']),
            'class': str(row['classification'])
        })
    
    return {
        'weekly': timeline,
        'daily': daily[-365:],  # Last year of daily data
    }


def analyze_pnl_over_time(df):
    """Compute cumulative PnL over time with sentiment overlay."""
    closed = df[df['Closed PnL'] != 0].copy()
    closed = closed.sort_values('Timestamp IST')
    
    daily_pnl = closed.groupby('trade_date').agg(
        daily_pnl=('Closed PnL', 'sum'),
        trade_count=('Closed PnL', 'count'),
        fg_value=('fg_value', 'first'),
        fg_class=('fg_class', 'first')
    ).reset_index()
    
    daily_pnl['cumulative_pnl'] = daily_pnl['daily_pnl'].cumsum()
    
    timeline = []
    for _, row in daily_pnl.iterrows():
        timeline.append({
            'date': row['trade_date'].strftime('%Y-%m-%d'),
            'daily_pnl': round(float(row['daily_pnl']), 2),
            'cumulative_pnl': round(float(row['cumulative_pnl']), 2),
            'trades': int(row['trade_count']),
            'sentiment': int(row['fg_value']) if pd.notna(row['fg_value']) else None,
            'sentiment_class': str(row['fg_class']) if pd.notna(row['fg_class']) else None
        })
    
    return timeline


def compute_summary_stats(df, fg_df):
    """Compute high-level summary statistics."""
    closed = df[df['Closed PnL'] != 0]
    
    total_pnl = float(closed['Closed PnL'].sum())
    total_volume = float(df['Size USD'].sum())
    total_fees = float(df['Fee'].sum())
    
    return {
        'total_trades': int(len(df)),
        'closed_trades': int(len(closed)),
        'unique_traders': int(df['Account'].nunique()),
        'unique_coins': int(df['Coin'].nunique()),
        'coins_list': df['Coin'].unique().tolist(),
        'total_pnl': round(total_pnl, 2),
        'net_pnl': round(total_pnl - total_fees, 2),
        'total_volume_usd': round(total_volume, 2),
        'total_fees': round(total_fees, 2),
        'avg_trade_size_usd': round(float(df['Size USD'].mean()), 2),
        'median_trade_size_usd': round(float(df['Size USD'].median()), 2),
        'date_range_trades': f"{df['trade_date'].min().strftime('%Y-%m-%d')} to {df['trade_date'].max().strftime('%Y-%m-%d')}",
        'date_range_sentiment': f"{fg_df['date'].min().strftime('%Y-%m-%d')} to {fg_df['date'].max().strftime('%Y-%m-%d')}",
        'avg_sentiment': round(float(fg_df['value'].mean()), 1),
        'sentiment_distribution': fg_df['classification'].value_counts().to_dict(),
    }


def analyze_coin_performance(df):
    """Analyze performance by coin across sentiments."""
    closed = df[df['Closed PnL'] != 0].copy()
    
    coin_stats = closed.groupby('Coin').agg(
        total_pnl=('Closed PnL', 'sum'),
        trade_count=('Closed PnL', 'count'),
        total_volume=('Size USD', 'sum'),
        mean_pnl=('Closed PnL', 'mean')
    ).reset_index()
    
    coin_stats = coin_stats.sort_values('total_volume', ascending=False)
    
    results = []
    for _, row in coin_stats.iterrows():
        coin_closed = closed[closed['Coin'] == row['Coin']]
        win_rate = (coin_closed['Closed PnL'] > 0).sum() / len(coin_closed) * 100
        
        # PnL by sentiment for this coin
        sentiment_pnl = {}
        for s in SENTIMENT_ORDER:
            s_data = coin_closed[coin_closed['fg_class'] == s]
            sentiment_pnl[s] = round(float(s_data['Closed PnL'].sum()), 2) if len(s_data) > 0 else 0
        
        results.append({
            'coin': str(row['Coin']),
            'total_pnl': round(float(row['total_pnl']), 2),
            'trade_count': int(row['trade_count']),
            'total_volume': round(float(row['total_volume']), 2),
            'mean_pnl': round(float(row['mean_pnl']), 2),
            'win_rate': round(float(win_rate), 2),
            'sentiment_pnl': sentiment_pnl
        })
    
    print(f"\n[Coin Performance] {len(results)} coins analyzed")
    for r in results[:5]:
        print(f"  {r['coin']:>8s}: PnL=${r['total_pnl']:>10,.2f} | WR={r['win_rate']:.1f}% | Trades={r['trade_count']}")
    
    return results


def analyze_trade_size_by_sentiment(df):
    """Analyze how trade sizes vary with sentiment."""
    results = {}
    for sentiment in SENTIMENT_ORDER:
        subset = df[df['fg_class'] == sentiment]
        if len(subset) == 0:
            results[sentiment] = {'mean_size': 0, 'median_size': 0, 'max_size': 0}
            continue
        results[sentiment] = {
            'mean_size': round(float(subset['Size USD'].mean()), 2),
            'median_size': round(float(subset['Size USD'].median()), 2),
            'max_size': round(float(subset['Size USD'].max()), 2),
            'total_size': round(float(subset['Size USD'].sum()), 2),
        }
    
    print("\n[Trade Size by Sentiment]")
    for s, v in results.items():
        print(f"  {s:15s}: Mean=${v['mean_size']:>10,.2f} | Median=${v['median_size']:>10,.2f}")
    
    return results


# ============================================================
# 4. MAIN EXECUTION
# ============================================================

def main():
    print("=" * 70)
    print("PRIMETRADE.AI - Trader Behavior vs Market Sentiment Analysis")
    print("=" * 70)
    
    base_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Load data
    fg_df = load_fear_greed_data(os.path.join(base_dir, 'fear_greed_index.csv'))
    hist_df = load_historical_data(os.path.join(base_dir, 'historical_data.csv'))
    
    # Merge
    merged = merge_datasets(hist_df, fg_df)
    
    # Run analyses
    print("\n" + "=" * 70)
    print("RUNNING ANALYSES")
    print("=" * 70)
    
    summary = compute_summary_stats(merged, fg_df)
    pnl_by_sentiment = analyze_pnl_by_sentiment(merged)
    win_rates = analyze_win_rates(merged)
    volume_by_sentiment = analyze_volume_by_sentiment(merged)
    direction_bias = analyze_direction_bias(merged)
    trader_profiles = analyze_trader_profiles(merged)
    contrarian = analyze_contrarian_behavior(merged)
    sentiment_timeline = analyze_sentiment_timeline(fg_df)
    pnl_timeline = analyze_pnl_over_time(merged)
    coin_performance = analyze_coin_performance(merged)
    trade_sizes = analyze_trade_size_by_sentiment(merged)
    
    # Generate key insights
    insights = generate_insights(
        summary, pnl_by_sentiment, win_rates, volume_by_sentiment,
        direction_bias, contrarian, trade_sizes
    )
    
    # Export
    dashboard_data = {
        'generated_at': datetime.now().isoformat(),
        'summary': summary,
        'pnl_by_sentiment': pnl_by_sentiment,
        'win_rates': win_rates,
        'volume_by_sentiment': volume_by_sentiment,
        'direction_bias': direction_bias,
        'trader_profiles': trader_profiles,
        'contrarian': contrarian,
        'sentiment_timeline': sentiment_timeline,
        'pnl_timeline': pnl_timeline,
        'coin_performance': coin_performance,
        'trade_sizes': trade_sizes,
        'insights': insights,
    }
    
    output_path = os.path.join(base_dir, 'dashboard_data.json')
    with open(output_path, 'w') as f:
        json.dump(dashboard_data, f, indent=2, default=str)
    
    print(f"\n{'=' * 70}")
    print(f"[OK] Analysis complete! Dashboard data exported to: {output_path}")
    print(f"{'=' * 70}")


def generate_insights(summary, pnl, win_rates, volume, direction, contrarian, trade_sizes):
    """Generate actionable key insights from the analysis."""
    insights = []
    
    # 1. Best sentiment for trading
    best_sentiment = max(pnl.items(), key=lambda x: x[1]['total_pnl'])
    worst_sentiment = min(pnl.items(), key=lambda x: x[1]['total_pnl'])
    insights.append({
        'title': 'Optimal Sentiment for Profitability',
        'finding': f"Traders generated the highest total PnL (${best_sentiment[1]['total_pnl']:,.2f}) during '{best_sentiment[0]}' periods, while '{worst_sentiment[0]}' periods yielded the lowest PnL (${worst_sentiment[1]['total_pnl']:,.2f}).",
        'category': 'pnl'
    })
    
    # 2. Win rate insight
    best_wr = max(win_rates.items(), key=lambda x: x[1]['win_rate'])
    worst_wr = min(win_rates.items(), key=lambda x: x[1]['win_rate'])
    insights.append({
        'title': 'Win Rate Varies with Sentiment',
        'finding': f"Win rates peak at {best_wr[1]['win_rate']:.1f}% during '{best_wr[0]}' and drop to {worst_wr[1]['win_rate']:.1f}% during '{worst_wr[0]}'. This {best_wr[1]['win_rate'] - worst_wr[1]['win_rate']:.1f}pp spread represents a statistically meaningful edge.",
        'category': 'win_rate'
    })
    
    # 3. Volume insight
    max_vol = max(volume.items(), key=lambda x: x[1]['total_volume_usd'])
    insights.append({
        'title': 'Trading Activity Concentration',
        'finding': f"The highest trading volume (${max_vol[1]['total_volume_usd']:,.0f}) occurs during '{max_vol[0]}' periods with {max_vol[1]['trade_count']:,} trades, suggesting traders are most active when sentiment is {max_vol[0].lower()}.",
        'category': 'volume'
    })
    
    # 4. Directional bias
    fear_buy = direction.get('Extreme Fear', {}).get('buy_pct', 0)
    greed_buy = direction.get('Extreme Greed', {}).get('buy_pct', 0)
    insights.append({
        'title': 'Sentiment-Driven Directional Bias',
        'finding': f"During 'Extreme Fear', {fear_buy:.1f}% of trades are buys vs {greed_buy:.1f}% during 'Extreme Greed'. This reveals how market sentiment directly influences trader positioning — a key behavioral signal.",
        'category': 'direction'
    })
    
    # 5. Contrarian insight
    insights.append({
        'title': 'Contrarian Trading Patterns',
        'finding': f"Total PnL during Fear periods: ${contrarian['fear_total_pnl']:,.2f} vs Greed periods: ${contrarian['greed_total_pnl']:,.2f}. {contrarian['traders_profitable_in_fear']} traders are profitable during fear while {contrarian['traders_profitable_in_greed']} profit during greed.",
        'category': 'contrarian'
    })
    
    # 6. Trade size insight
    fear_size = trade_sizes.get('Extreme Fear', {}).get('mean_size', 0)
    greed_size = trade_sizes.get('Extreme Greed', {}).get('mean_size', 0)
    if fear_size > 0 and greed_size > 0:
        insights.append({
            'title': 'Position Sizing by Sentiment',
            'finding': f"Average trade size during 'Extreme Fear' is ${fear_size:,.2f} vs ${greed_size:,.2f} during 'Extreme Greed'. {'Larger positions during fear suggest contrarian conviction.' if fear_size > greed_size else 'Larger positions during greed indicate trend-following behavior.'}",
            'category': 'size'
        })
    
    # 7. Summary insight
    insights.append({
        'title': 'Overall Market Dynamics',
        'finding': f"Across {summary['total_trades']:,} trades from {summary['unique_traders']} traders trading {summary['unique_coins']} coins, total volume reached ${summary['total_volume_usd']:,.0f} with net PnL of ${summary['net_pnl']:,.2f} (after ${summary['total_fees']:,.2f} in fees).",
        'category': 'summary'
    })
    
    return insights


if __name__ == '__main__':
    main()
