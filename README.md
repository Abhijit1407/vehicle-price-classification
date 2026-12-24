# Vehicle Price Tier Classification

Predicts whether a used-vehicle listing is **Budget**, **Mid-Range**, **Premium** or **Luxury** from the listing's details, using the Craigslist Cars and Trucks dataset (426,880 raw listings).

## Results

Test set: 39,901 listings of cars the model never saw during training.

| Model | Accuracy | Macro F1 | Macro AUC |
| --- | --- | --- | --- |
| Majority-class baseline (always Mid-Range) | 37.7% | 0.137 | 0.500 |
| Logistic regression | 78.1% | 0.741 | 0.937 |
| Random forest | 78.4% | 0.746 | 0.941 |
| **XGBoost** | **81.8%** (95% CI about ±0.4) | **0.788** | **0.958** |
| XGBoost, balanced class weights | 81.3% | 0.784 | 0.956 |

XGBoost by price tier:

| Tier | Price | Precision | Recall | Test listings |
| --- | --- | --- | --- | --- |
| Budget | up to $8,000 | 86.8% | 86.4% | 14,832 |
| Mid-Range | $8,000 to $20,000 | 79.1% | 81.8% | 15,050 |
| Premium | $20,000 to $40,000 | 79.2% | 77.8% | 8,041 |
| Luxury | above $40,000 | 76.3% | 64.4% | 1,978 |

Luxury is the hardest tier. Balanced class weights raise its recall to 75.2% but lower its precision to 65.0%, with about the same F1.

![Confusion matrix](outputs/figures/confusion_matrix.png)

## Data cleaning

| Step | Listings remaining |
| --- | --- |
| Raw listings | 426,880 |
| Price between $500 and $200,000 | 384,662 |
| Year between 1980 and 2021 | 375,440 |
| Odometer between 1 and 300,000 miles | 370,102 |
| Manufacturer present | 358,200 |
| Repeat VINs removed (same car posted again) | 230,914 |
| Exact repeat postings removed | 199,454 |

About 44% of otherwise usable listings were repeats. Keeping them would let copies of one car sit in both training and testing.

## Method

- **Split by car:** 139,593 training, 19,960 validation and 39,901 test listings. A car (by VIN, or by make, model, year and mileage when the VIN is missing) appears in only one of them.
- **No price leakage:** all 30 features come from the listing itself. Encoders, scaling and the list of common models are fitted on training rows only.
- **Reproducible:** fixed seed (42). Library versions are recorded in `outputs/results_summary.json`.

## Run it

1. Download `vehicles.csv` from the [Kaggle dataset](https://www.kaggle.com/datasets/austinreese/craigslist-carstrucks-data) into `data/raw/`.
2. With Docker running:

```bash
docker run --rm -v "$PWD:/app" -w /app python:3.13-slim sh -c \
  "pip install -q -r requirements-pipeline.txt && python -m src.vehicle_pipeline --output outputs"
```

## Limitations

- Prices are Craigslist asking prices, not sale prices.
- The data is a US snapshot from 2021, so current market prices will differ.
- Results come from one random split, not a time-based split or cross-validation. The interval above reflects test-set sampling only.
- Hyperparameters were not tuned by search.
- Duplicate detection is imperfect for listings without a valid VIN.

## Project history

This began as a group project for ALY 6040 Data Mining Applications at Northeastern University (June 2025) by Muskan Bhatt, Aliena Iqbal Hussain Abidi, Abhijit More, Parth Kothari and Shubh Dave.

This started as a five-person group project for ALY 6040 Data Mining Applications at Northeastern University (June 2025), with Muskan Bhatt, Aliena Iqbal Hussain Abidi, Parth Kothari and Shubh Dave.

In December 2026 I rebuilt the modeling pipeline after finding two problems in the original:

- **Far less data than reported.** The input file had 304,798 rows, but only 6,019 contained data, so the models used 5,765 listings.
- **Test data leaked into preparation.** Missing values were filled and features selected using all rows, before the train/test split.

The current pipeline in `src/` starts from the raw Kaggle file and fixes both. The notebooks, report and `results/` folder are kept as the original coursework. Their figures, including the 74.2% accuracy, are superseded by the results above.

## License

MIT. See [LICENSE](LICENSE).