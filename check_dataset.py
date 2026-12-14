import pandas as pd

df = pd.read_csv('proyek_mining/ml_ready_steam_clean.csv')
witcher = df[df['game_name'].str.contains('Witcher', case=False, na=False)]
print("=== Witcher di dataset ===")
print(witcher[['game_name','app_id']].drop_duplicates())

popular = ['Witcher', 'Cyberpunk', 'Portal', 'Terraria', 'Manor Lords', 'Left 4 Dead']
print("\n=== Cek game populer ===")
for g in popular:
    found = df[df['game_name'].str.contains(g, case=False, na=False)]['game_name'].drop_duplicates().tolist()
    status = "ADA" if found else "TIDAK ADA"
    print(f"[{status}] {g}: {found[:3]}")

print(f"\nTotal game unik: {df['game_name'].nunique()}")
print(f"Total baris: {len(df)}")
