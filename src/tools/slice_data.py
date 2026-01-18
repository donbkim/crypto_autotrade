import pandas as pd
import os

# 설정: 원본 파일 경로와 타겟 파일 경로
source_files = [
    "./cache/KRWBTC_1m_2025-06-11_2026-01-11.csv",
    "./cache/KRWETH_1m_2025-06-11_2026-01-11.csv",
    "./cache/KRWXRP_1m_2025-06-11_2026-01-11.csv",
]
target_file_suffix = "_DecFull.csv"
start_date = "2025-12-01"
end_date = "2026-01-01"

for source_file in source_files:
    target_file = os.path.splitext(source_file)[0] + target_file_suffix
    print(f"Loading {source_file}...")

    try:
        # 데이터 로드
        df = pd.read_csv(source_file)
        
        # 날짜 컬럼 자동 인식
        date_col = None
        for col in df.columns:
            if 'date' in col.lower() or 'time' in col.lower():
                date_col = col
                break
        
        if date_col:
            # 날짜 필터링
            df[date_col] = pd.to_datetime(df[date_col])
            mask = (df[date_col] >= start_date) & (df[date_col] < end_date)
            sliced_df = df.loc[mask]
            
            print(f"Slicing data from {start_date} to {end_date}...")
            print(f"Original rows: {len(df)}")
            print(f"Sliced rows: {len(sliced_df)}")
            
            if len(sliced_df) > 0:
                sliced_df.to_csv(target_file, index=False)
                print(f"Success! Saved to {target_file}")
            else:
                print("Error: No data found in the specified date range.")
        else:
            print("Error: Could not identify datetime column.")

    except Exception as e:
        print(f"Error occurred: {e}")
