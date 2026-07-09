"""
Downloads klines for all clean USDT perpetual futures from the Binance data vault.
Outputs: data/static/universe_{interval}/{SYMBOL}/*.parquet

Usage:
    python download_universe.py                      # 1d klines (default)
    python download_universe.py --interval 5m        # 5-minute klines
    python download_universe.py --interval 1h        # 1-hour klines
    python download_universe.py --dry-run                        # print symbol list only
    python download_universe.py --limit N                        # first N symbols (for testing)
    python download_universe.py --symbols BTCUSDT ETHUSDT SOLUSDT  # specific symbols only
"""

import gc
import sys
import time
import zipfile
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
import pyarrow as pa
import pyarrow.parquet as pq
import polars as pl
from tqdm import tqdm

WORKERS = 8

BUCKET = 'https://s3-ap-northeast-1.amazonaws.com/data.binance.vision'
KLINES_PREFIX = 'data/futures/um/monthly/klines/'
DEFAULT_INTERVAL = '1d'
STATIC_DIR = Path(__file__).parent

# Tokenised equities, ETFs, and commodity tokens — not crypto
NON_CRYPTO = {
    # US equities
    'AAPLUSDT', 'AMZNUSDT', 'NVDAUSDT', 'TSLAUSDT', 'MSFTUSDT', 'GOOGLUSDT',
    'BRKBUSDT', 'JPMUSDT', 'INTCUSDT', 'QCOMUSDT', 'HOODUSDT', 'UBERUSDT',
    'RKLBUSDT', 'DISUSDT', 'BILLUSDT',
    # ETFs
    'EWJUSDT', 'EWYUSDT', 'QQQUSDT', 'SPYUSDT', 'SOXLUSDT',
    # Commodities / metals
    'XAUUSDT', 'XAGUSDT', 'XPDUSDT', 'XPTUSDT', 'NATGASUSDT', 'COPPERUSDT',
}


def list_S3Prefixes(prefix: str) -> list:
    """
    Description:
    Lists CommonPrefixes (subdirectories) at an S3 bucket path.

    Args:
        - prefix (str): S3 key prefix to list under

    Returns:
        - list of prefix strings
    """
    # step: query s3 xml api
    resp = requests.get(f"{BUCKET}?prefix={prefix}&delimiter=/")
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}

    # step: extract CommonPrefixes
    return [c.find('s3:Prefix', ns).text for c in root.findall('s3:CommonPrefixes', ns)]


def list_S3ZipFiles(prefix: str) -> list:
    """
    Description:
    Lists all .zip file URLs under an S3 prefix.

    Args:
        - prefix (str): S3 key prefix to search

    Returns:
        - list of absolute URLs to zip files
    """
    # step: query s3 xml api
    resp = requests.get(f"{BUCKET}?prefix={prefix}&delimiter=/")
    resp.raise_for_status()
    root = ET.fromstring(resp.content)
    ns = {'s3': 'http://s3.amazonaws.com/doc/2006-03-01/'}

    # step: extract zip file keys
    return [
        f"{BUCKET}/{c.find('s3:Key', ns).text}"
        for c in root.findall('s3:Contents', ns)
        if c.find('s3:Key', ns).text.endswith('.zip')
    ]


def discover_Symbols() -> list:
    """
    Description:
    Fetches all clean USDT perpetual futures symbols from the Binance data vault.
    Excludes dated contracts, settled contracts, and non-crypto tokens.

    Returns:
        - sorted list of symbol strings e.g. ['BTCUSDT', 'ETHUSDT', ...]
    """
    # step: list all top-level symbol prefixes
    prefixes = list_S3Prefixes(KLINES_PREFIX)

    symbols = []
    for prefix in prefixes:
        symbol = prefix.rstrip('/').split('/')[-1]

        # step: apply filters for clean perpetuals
        if not symbol.endswith('USDT'):
            continue
        if '_' in symbol:           # dated quarterly e.g. BTCUSDT_210326
            continue
        if 'SETTLED' in symbol:
            continue
        if symbol in NON_CRYPTO:
            continue

        symbols.append(symbol)

    # step: return sorted list
    return sorted(symbols)


def download_File(url: str, destPath: Path) -> None:
    """
    Description:
    Downloads a file from URL with a progress bar.

    Args:
        - url (str): file URL
        - destPath (Path): destination path

    Returns:
        - None
    """
    # step: stream download silently (parallel threads make per-file bars unusable)
    resp = requests.get(url, stream=True)
    resp.raise_for_status()
    try:
        with open(destPath, 'wb') as f:
            for chunk in resp.iter_content(chunk_size=8192):
                f.write(chunk)
    finally:
        resp.close()
        del resp
        gc.collect(generation=2)


def convert_CsvToParquet(csvPath: Path) -> None:
    """
    Description:
    Converts a klines CSV to Parquet (snappy), normalises timestamps to ms,
    then deletes the CSV.

    Args:
        - csvPath (Path): path to klines CSV file

    Returns:
        - None
    """
    # step: read small sample to detect precision and check for headers
    sample = pl.read_csv(csvPath, has_header=False, n_rows=5, infer_schema_length=5)
    skip = 0
    try:
        float(str(sample[0, 0]))
    except (ValueError, TypeError):
        skip = 1

    if skip:
        sample = sample[1:]

    ts_val = float(str(sample[0, 0]))
    divisor = 1_000_000 if ts_val > 1e17 else (1_000 if ts_val > 1e14 else 1)

    del sample
    gc.collect(generation=2)

    # step: stream csv -> parquet in batches
    parquetPath = csvPath.with_suffix('.parquet')
    reader = pl.read_csv_batched(
        csvPath,
        has_header=False,
        skip_rows=skip,
        batch_size=500_000,
        infer_schema_length=10000,
        schema_overrides={'column_0': pl.Float64, 'column_6': pl.Float64},
    )
    writer = None

    while True:
        try:
            batches = reader.next_batches(1)
            if not batches:
                break
            df = batches[0]
        except StopIteration:
            break

        # step: normalise open_time (col 0) and close_time (col 6) to ms
        if divisor != 1:
            cols = df.columns
            df = df.with_columns([
                (pl.col(cols[0]).cast(pl.Float64) / divisor).cast(pl.Int64).alias(cols[0]),
                (pl.col(cols[6]).cast(pl.Float64) / divisor).cast(pl.Int64).alias(cols[6]),
            ])

        arrow = df.to_arrow()
        if writer is None:
            writer = pq.ParquetWriter(parquetPath, arrow.schema, compression='snappy')
        writer.write_table(arrow)

        del df, arrow
        gc.collect(generation=2)

    del reader
    if writer:
        writer.close()

    pa.default_memory_pool().release_unused()
    gc.collect(generation=2)

    # step: delete csv with retry for Windows file locking
    for attempt in range(5):
        try:
            csvPath.unlink()
            break
        except PermissionError:
            time.sleep(0.5)
            gc.collect(generation=2)


def download_Symbol(symbol: str, interval: str, out_dir: Path) -> int:
    """
    Description:
    Downloads all available klines for a symbol at the given interval.
    Skips monthly files that already exist as parquet.

    Args:
        - symbol (str): e.g. 'BTCUSDT'
        - interval (str): Binance kline interval, e.g. '1d', '5m', '1h'
        - out_dir (Path): root output directory for this interval

    Returns:
        - int: number of new files downloaded
    """
    # step: build s3 prefix for this symbol and interval
    prefix = f"{KLINES_PREFIX}{symbol}/{interval}/"
    outDir = out_dir / symbol
    outDir.mkdir(parents=True, exist_ok=True)

    # step: list available zip files
    zipUrls = list_S3ZipFiles(prefix)
    if not zipUrls:
        return 0

    downloaded = 0
    for zipUrl in zipUrls:
        filename = zipUrl.split('/')[-1]
        parquetPath = outDir / filename.replace('.zip', '.parquet')

        # step: skip if already converted
        if parquetPath.exists():
            continue

        tempZip = outDir / filename
        try:
            download_File(zipUrl, tempZip)

            with zipfile.ZipFile(tempZip, 'r') as zf:
                zf.extractall(outDir)
            tempZip.unlink()

            for csvFile in outDir.glob('*.csv'):
                convert_CsvToParquet(csvFile)

            downloaded += 1

        except Exception as e:
            tqdm.write(f"  Error on {filename}: {e}")
            if tempZip.exists():
                tempZip.unlink()
        finally:
            pa.default_memory_pool().release_unused()
            gc.collect(generation=2)

    return downloaded


def main():
    """
    Description:
    Entry point. Discovers all clean USDT perpetuals, then downloads klines
    at the requested interval for each in parallel.

    Args:
        - None (reads sys.argv)

    Returns:
        - None
    """
    dry_run = '--dry-run' in sys.argv
    limit = None
    interval = DEFAULT_INTERVAL
    explicit_symbols = None

    args = sys.argv[1:]
    if '--limit' in args:
        idx = args.index('--limit')
        limit = int(args[idx + 1])
    if '--interval' in args:
        idx = args.index('--interval')
        interval = args[idx + 1]
    if '--symbols' in args:
        idx = args.index('--symbols')
        explicit_symbols = []
        for arg in args[idx + 1:]:
            if arg.startswith('--'):
                break
            explicit_symbols.append(arg.upper())

    out_dir = STATIC_DIR / f'universe_{interval}'

    # step: discover or use explicit symbol list
    if explicit_symbols:
        symbols = explicit_symbols
        print(f"Using {len(symbols)} explicit symbol(s)")
    else:
        print("Discovering symbols from Binance data vault...")
        symbols = discover_Symbols()

    if limit:
        symbols = symbols[:limit]

    print(f"Found {len(symbols)} clean USDT perpetuals")
    print(f"Interval  : {interval}")
    print(f"Output dir: {out_dir}")

    if dry_run:
        for s in symbols:
            print(f"  {s}")
        return

    # step: download klines for all symbols in parallel
    out_dir.mkdir(parents=True, exist_ok=True)

    with ThreadPoolExecutor(max_workers=WORKERS) as executor:
        futures = {executor.submit(download_Symbol, s, interval, out_dir): s for s in symbols}
        with tqdm(total=len(symbols), desc="Universe") as pbar:
            for future in as_completed(futures):
                symbol = futures[future]
                try:
                    n = future.result()
                    if n:
                        tqdm.write(f"  {symbol}: +{n} files")
                except Exception as e:
                    tqdm.write(f"  {symbol}: ERROR {e}")
                pbar.update(1)

    print(f"\nDone. Data at: {out_dir}")


if __name__ == '__main__':
    pa.set_memory_pool(pa.system_memory_pool())
    main()
