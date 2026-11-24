# Basic libraries
import os
import json
import urllib.parse
import urllib.request
from datetime import datetime, timedelta
import collections
import pandas as pd
import yfinance as yf
from tqdm import tqdm
import warnings
warnings.filterwarnings("ignore")


class DataEngine:
    def __init__(self, args):
        print("\n--> Data engine has been initialized...")
        self.args = args

        # Stocks list
        self.directory_path = str(os.path.dirname(os.path.abspath(__file__)))
        self.stocks_file_path = f"{self.directory_path}/{self.args.stocks_file_path}"
        self.stocks_list = []

        # Load stock names in a list
        self.load_stocks_from_file()

        # Dictionary to store data. This will only store and save data if the argument is_save_dictionary is 1.
        self.data_dictionary = {}

        # Data length
        self.stock_data_length = []

    def load_stocks_from_file(self):
        """
        Load stock names from the file
        """
        print("Loading all stocks from file...")
        stocks_list = open(self.stocks_file_path, "r").readlines()
        stocks_list = [str(item).strip("\n") for item in stocks_list]

        # Load symbols
        stocks_list = list(sorted(set(stocks_list)))
        print("Total number of stocks: %d" % len(stocks_list))
        self.stocks_list = stocks_list

    def get_most_frequent_key(self, input_list):
        counter = collections.Counter(input_list)
        return list(counter.keys())[0]

    def get_data(self, symbol):
        """
        Get stock data from yahoo finance.
        """
        future_prices = None
        historical_prices = None
        # Find period
        if self.args.data_granularity_minutes == 1:
            period = "7d"
            interval = str(self.args.data_granularity_minutes) + "m"
        if self.args.data_granularity_minutes == 3600:
            period = "5y"
            interval = "1d"
        else:
            period = "30d"
            interval = str(self.args.data_granularity_minutes) + "m"

        # Get stock price
        try:
            data_source = getattr(self.args, "data_source", "yahoo_finance")
            if data_source == "tradytics":
                api_key = os.environ.get("TRADYTICS_API_KEY")
                if not api_key:
                    raise ValueError(
                        "Set TRADYTICS_API_KEY to use --data_source tradytics "
                        "(free key at https://tradytics.com/developer/keys)"
                    )
                tf_map = {1: ("1m", 7), 5: ("5m", 30), 10: ("5m", 30), 15: ("15m", 30), 30: ("30m", 30), 60: ("1h", 30), 3600: ("1d", 1825)}
                timeframe, lookback_days = tf_map.get(self.args.data_granularity_minutes, ("1d", 365))
                start_date = (datetime.utcnow() - timedelta(days=lookback_days)).strftime("%Y-%m-%d")
                query = urllib.parse.urlencode({
                    "symbol": symbol.upper(),
                    "timeframe": timeframe,
                    "from": start_date,
                    "limit": 5000,
                    "apiKey": api_key,
                })
                req = urllib.request.Request(
                    f"https://tradytics.com/api/public/v1/stocks/bars?{query}",
                    headers={"Accept": "application/json", "User-Agent": "tradytics-eiten"},
                )
                with urllib.request.urlopen(req, timeout=30) as resp:
                    rows = json.loads(resp.read().decode("utf-8")).get("data") or []
                if not rows:
                    return [], [], True
                stock_prices = pd.DataFrame([
                    {
                        "Date": r.get("time"),
                        "Open": float(r.get("open", 0)),
                        "High": float(r.get("high", 0)),
                        "Low": float(r.get("low", 0)),
                        "Close": float(r.get("close", 0)),
                        "Volume": float(r.get("volume") or 0),
                    }
                    for r in rows
                ])
            else:
                # Stock price from Yahoo Finance
                stock_prices = yf.download(
                    tickers=symbol,
                    period=period,
                    interval=interval,
                    auto_adjust=False,
                    progress=False)
                stock_prices = stock_prices.reset_index()
                try:
                    stock_prices = stock_prices.drop(columns=["Adj Close"])
                except Exception as e:
                    print("Exception", e)

            data_length = stock_prices.shape[0]
            self.stock_data_length.append(data_length)

            # After getting some data, ignore partial data from yfinance
            # based on number of data samples
            if len(self.stock_data_length) > 5:
                most_frequent_key = self.get_most_frequent_key(
                    self.stock_data_length)
                if (data_length != most_frequent_key and
                    data_length != self.args.history_to_use and
                        symbol != self.args.market_index):  # Needs index
                    return [], [], True

            if self.args.history_to_use == "all":
                # For some reason, yfinance gives some 0
                # values in the first index
                stock_prices = stock_prices.iloc[1:]
            else:
                stock_prices = stock_prices.iloc[-self.args.history_to_use:]

            if self.args.is_test == 1:
                future_prices = stock_prices.iloc[-self.args.future_bars:]
                historical_prices = stock_prices.iloc[:-self.args.future_bars]
            else:
                historical_prices = stock_prices

            if stock_prices.shape[0] == 0:
                return [], [], True
        except Exception as e:
            print("Exception", e)
            return [], [], True

        return historical_prices, future_prices.values.tolist(), False

    def get_market_index_price(self):
        """
        Gets market index price e.g SPY. One can change it to some other index
        """
        symbol = self.args.market_index
        stock_price_data, future_prices, not_found = self.get_data(symbol)
        if not_found:
            return None, None

        return stock_price_data, future_prices

    def collect_data_for_all_tickers(self):
        """
        Iterates over all symbols and collects their data
        """

        print("Loading data for all stocks...")
        symbol_names = []
        historical_price = []
        future_price = []

        # Any stock with very low volatility is ignored.
        # You can change this line to address that.
        for i in tqdm(range(len(self.stocks_list))):
            symbol = self.stocks_list[i]
            try:
                stock_price_data, future_prices, not_found = self.get_data(
                    symbol)
                if not not_found:
                    # Add to lists
                    symbol_names.append(symbol)
                    historical_price.append(stock_price_data)
                    future_price.append(future_prices)
            except Exception as e:
                print("Exception", e)
                continue

        # Sometimes, there are some errors in feature generation or price
        # extraction, let us remove that stuff
        historical_price_info, future_price_info, symbol_names = self.remove_bad_data(
            historical_price, future_price, symbol_names)
        for i in range(0, len(symbol_names)):
            self.data_dictionary[symbol_names[i]] = {
                "historical_prices": historical_price_info[i],
                "future_prices": future_price_info[i]}

        return self.data_dictionary

    def remove_bad_data(self, historical_price, future_price, symbol_names):
        """
        Remove bad data i.e data that had some errors while scraping or feature generation

        *** This can be much more improved with dicts and filter function.
        """

        length_dictionary = collections.Counter(
            [i.shape[0] for i in historical_price])
        length_dictionary = list(length_dictionary.keys())
        most_common_length = length_dictionary[0]

        filtered_historical_price, filtered_future_prices, filtered_symbols = [], [], [], 
        for i in range(len(future_price)):
            if historical_price[i].shape[0] == most_common_length:
                filtered_symbols.append(symbol_names[i])
                filtered_historical_price.append(historical_price[i])
                filtered_future_prices.append(future_price[i])

        return filtered_historical_price, filtered_future_prices, filtered_symbols
