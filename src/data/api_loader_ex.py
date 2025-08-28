"""
Generic API data loader with caching and pagination.

This is a simple example of how to load data from REST APIs.
Copy and modify this for your project-specific API endpoints.
"""

from __future__ import annotations
import pandas as pd
import requests
from typing import Optional, Dict, Any
from pathlib import Path
import time


def load_api_data(
    base_url: str,
    endpoint: str = "/data",
    params: Optional[Dict[str, Any]] = None,
    auth_token: Optional[str] = None,
    page_size: int = 1000,
    max_records: Optional[int] = None,
    cache_path: Optional[str] = None,
) -> pd.DataFrame:
    """Load data from a REST API with pagination support.

    Args:
        base_url: Base URL of the API
        endpoint: API endpoint path 
        params: Additional query parameters
        auth_token: Authentication token if required
        page_size: Number of records per API call
        max_records: Maximum total records to fetch (None for all)
        cache_path: Optional path to cache the data locally

    Returns:
        DataFrame with the loaded data
    """

    # Check cache first
    if cache_path and Path(cache_path).exists():
        print(f"Loading cached data from {cache_path}")
        return pd.read_parquet(cache_path)

    # Setup headers
    headers = {"Content-Type": "application/json"}
    if auth_token:
        headers["Authorization"] = f"Bearer {auth_token}"

    # Initialize pagination
    all_data = []
    page = 1
    total_fetched = 0

    print(f"Fetching data from {base_url}{endpoint}")

    while True:
        # Prepare request parameters
        request_params = {"page": page, "page_size": page_size, **(params or {})}

        # Limit page size if approaching max_records
        if max_records and (total_fetched + page_size) > max_records:
            request_params["page_size"] = max_records - total_fetched

        try:
            # Make API request
            response = requests.get(
                f"{base_url}{endpoint}", headers=headers, params=request_params, timeout=30
            )
            response.raise_for_status()

            # Parse response
            data = response.json()

            # Handle different response formats
            if isinstance(data, list):
                records = data
                has_more = len(records) == page_size
            elif isinstance(data, dict):
                # Common API response formats
                records = data.get("data") or data.get("results") or data.get("records") or []
                has_more = bool(data.get("has_more", data.get("has_next", len(records) == page_size)))
            else:
                raise ValueError(f"Unexpected API response format: {type(data)}")

            if not records:
                break

            all_data.extend(records)
            total_fetched += len(records)

            print(f"Fetched page {page}: {len(records)} records (total: {total_fetched})")

            # Check stopping conditions
            if not has_more or (max_records and total_fetched >= max_records):
                break

            page += 1

            # Rate limiting - be nice to APIs
            time.sleep(0.1)

        except requests.exceptions.RequestException as e:
            print(f"Error: API request failed: {e}")
            if page == 1:
                raise  # Re-raise if no data fetched yet
            else:
                print(f"Warning: Stopping at page {page-1} due to error")
                break

    if not all_data:
        raise ValueError("No data received from API")

    # Convert to DataFrame
    df = pd.DataFrame(all_data)

    print(f"Successfully loaded {len(df):,} records from API")

    # Cache the data
    if cache_path:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache_path, index=False)
        print(f"Cached data to {cache_path}")

    return df
