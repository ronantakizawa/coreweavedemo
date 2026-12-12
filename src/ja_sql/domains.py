"""Two synthetic Japanese business domains with the same shape but different vocabulary.

- factory (製造): the customer's database. Used ONLY for evaluation and the live demo.
- logistics (物流): a different company database. Used ONLY for training data.

Training and evaluation never share a database, table name or question, so a gain on
the factory eval set is a gain in skill (Japanese fiscal calendars, Japanese identifiers,
ratios, joins), not memorised answers.

db.build_db reads the names to build each database; questions.enumerate_questions reads them to write the questions
and their gold SQL.
"""

# Each domain maps a role to its Japanese name. The roles (factory / logistics):
#   site    plant / warehouse, with a name and a region
#   item    product / goods, with a name and a category
#   fact    daily production / shipment records: qty = units made / shipped, bad = defective units / returns
#   asset   equipment at a plant / delivery vehicle at a warehouse
#   event   stoppage / delay of an asset: a date, minutes and a cause
# The *_word entries are the words the question templates use. sites, cats, items, assets and causes are data values.
DOMAINS = {
    "factory": {
        "site": "工場", "site_id": "工場ID", "site_name": "工場名", "region": "所在地",
        "item": "製品", "item_id": "製品ID", "item_name": "製品名", "item_cat": "製品区分",
        "fact": "生産実績", "fact_id": "実績ID", "date": "生産日", "qty": "生産数", "bad": "不良数",
        "asset": "設備", "asset_id": "設備ID", "asset_name": "設備名",
        "event": "停止記録", "event_id": "記録ID", "event_date": "停止日",
        "minutes": "停止分", "cause": "原因",
        # wording used in questions
        "qty_word": "生産数", "bad_word": "不良数", "rate_word": "不良率",
        "minutes_word": "設備停止時間（分）", "cause_word": "原因",
        "sites": [("東京第一工場", "東京都"), ("名古屋工場", "愛知県"), ("大阪工場", "大阪府"),
                  ("福岡工場", "福岡県"), ("仙台工場", "宮城県")],
        "cats": ["電子部品", "樹脂部品", "金属部品"],
        "items": ["制御基板A", "制御基板B", "電源ユニット", "樹脂カバー", "樹脂ギア",
                  "金属フレーム", "アルミ筐体", "ステンレスシャフト"],
        "assets": ["プレス機", "射出成形機", "検査装置", "搬送ロボット"],
        "causes": ["材料不足", "設備故障", "段取り替え", "品質異常"],
    },
    "logistics": {
        "site": "倉庫", "site_id": "倉庫ID", "site_name": "倉庫名", "region": "地域",
        "item": "商品", "item_id": "商品ID", "item_name": "商品名", "item_cat": "カテゴリ",
        "fact": "出荷実績", "fact_id": "出荷ID", "date": "出荷日", "qty": "出荷数", "bad": "返品数",
        "asset": "配送車", "asset_id": "車両ID", "asset_name": "車種",
        "event": "遅延記録", "event_id": "記録ID", "event_date": "発生日",
        "minutes": "遅延分", "cause": "理由",
        "qty_word": "出荷数", "bad_word": "返品数", "rate_word": "返品率",
        "minutes_word": "配送遅延時間（分）", "cause_word": "理由",
        "sites": [("札幌倉庫", "北海道"), ("埼玉倉庫", "関東"), ("神戸倉庫", "関西"),
                  ("広島倉庫", "中国"), ("那覇倉庫", "沖縄")],
        "cats": ["食品", "日用品", "家電"],
        "items": ["冷凍餃子", "緑茶ペットボトル", "洗濯洗剤", "ティッシュ", "電気ケトル",
                  "ドライヤー", "インスタント麺", "炊飯器"],
        "assets": ["2トン車", "4トン車", "軽バン", "冷凍車"],
        "causes": ["渋滞", "積み込み遅れ", "天候", "車両故障"],
    },
}

# Data covers fiscal years 2023-2025 (2023-04-01 .. 2026-03-31).
FISCAL_YEARS = [2023, 2024, 2025]
START_DATE = "2023-04-01"
END_DATE = "2026-03-31"
