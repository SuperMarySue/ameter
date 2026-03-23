import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, Optional
import os

# Visualization configuration
VIZ_CONFIG = {
    "font": {
        "family": ["SimHei", "DejaVu Sans", "Arial Unicode MS"],
        "size": 12,
        "title_size": 16,
        "label_size": 14
    },
    "colors": {
        "primary": "#1f77b4",
        "secondary": "#ff7f0e",
        "accent": "#2ca02c",
        "warning": "#d62728"
    },
    "figure": {
        "size": (12, 8),
        "dpi": 100,
        "tight_layout": True
    },
    "style": "seaborn-v0_8"
}

# Analysis output configuration
OUTPUT_CONFIG = {
    "save_directory": "analysis_results",
    "csv_encoding": "utf-8-sig",
    "float_format": "%.2f"
}


def load_sales_data(file_path: str) -> pd.DataFrame:
    """Load sales data from CSV file."""
    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded data: {len(df)} rows")
        return df
    except Exception as e:
        raise RuntimeError(f"Failed to load data: {str(e)}")


def preprocess_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Separate data preprocessing function - adds derived columns
    without modifying the original data in-place.
    """
    processed_df = df.copy()
    
    # Add month column
    if 'date' in processed_df.columns:
        processed_df['date'] = pd.to_datetime(processed_df['date'], errors='coerce')
        processed_df['month'] = processed_df['date'].dt.month
    
    return processed_df


def detect_outliers_iqr(data: pd.Series) -> Tuple[float, float]:
    """Calculate IQR bounds for outlier detection."""
    q1 = data.quantile(0.25)
    q3 = data.quantile(0.75)
    iqr = q3 - q1
    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr
    return lower_bound, upper_bound


def clean_sales_data(df: pd.DataFrame) -> Tuple[pd.DataFrame, Dict]:
    """
    Comprehensive data cleaning with IQR for multiple numeric fields:
    - total_amount
    - quantity
    - unit_price
    """
    cleaned_df = df.copy()
    cleaning_stats = {}
    
    numeric_columns = ['total_amount', 'quantity', 'unit_price']
    
    for col in numeric_columns:
        if col in cleaned_df.columns:
            lower, upper = detect_outliers_iqr(cleaned_df[col])
            outliers = (cleaned_df[col] < lower) | (cleaned_df[col] > upper)
            cleaning_stats[col] = {
                "lower_bound": lower,
                "upper_bound": upper,
                "outliers_count": outliers.sum(),
                "outliers_percentage": (outliers.sum() / len(cleaned_df)) * 100
            }
            cleaned_df = cleaned_df[~outliers]
    
    return cleaned_df, cleaning_stats


def basic_statistics(df: pd.DataFrame) -> Dict:
    """Calculate basic statistics without modifying input DataFrame."""
    stats = {
        "total_records": len(df),
        "total_sales": df['total_amount'].sum() if 'total_amount' in df.columns else 0,
        "average_order_value": df['total_amount'].mean() if 'total_amount' in df.columns else 0,
        "total_quantity": df['quantity'].sum() if 'quantity' in df.columns else 0,
        "unique_products": df['product_id'].nunique() if 'product_id' in df.columns else 0
    }
    
    if 'month' in df.columns:
        stats["monthly_sales"] = df.groupby('month')['total_amount'].sum().to_dict()
    
    return stats


def save_analysis_results(results: Dict, filename: str = "analysis_results.csv") -> bool:
    """Save analysis results to CSV file."""
    try:
        os.makedirs(OUTPUT_CONFIG["save_directory"], exist_ok=True)
        output_path = os.path.join(OUTPUT_CONFIG["save_directory"], filename)
        
        flat_results = {}
        for key, value in results.items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    flat_results[f"{key}_{sub_key}"] = sub_value
            else:
                flat_results[key] = value
        
        results_df = pd.DataFrame([flat_results])
        results_df.to_csv(output_path, index=False, encoding=OUTPUT_CONFIG["csv_encoding"],
                          float_format=OUTPUT_CONFIG["float_format"])
        
        print(f"Analysis results saved to: {output_path}")
        return True
    except Exception as e:
        print(f"Error saving analysis results: {str(e)}")
        return False


def configure_visualization():
    """Configure matplotlib/seaborn with centralized settings."""
    try:
        plt.style.use(VIZ_CONFIG["style"])
        plt.rcParams['font.family'] = VIZ_CONFIG["font"]["family"]
        plt.rcParams['font.size'] = VIZ_CONFIG["font"]["size"]
        plt.rcParams['axes.unicode_minus'] = False
    except Exception as e:
        print(f"Warning: Could not configure visualization: {str(e)}")


def create_sales_visualizations(df: pd.DataFrame) -> bool:
    """Create sales visualizations with centralized configuration."""
    configure_visualization()
    
    try:
        fig, axes = plt.subplots(2, 1, figsize=VIZ_CONFIG["figure"]["size"],
                               dpi=VIZ_CONFIG["figure"]["dpi"])
        
        if 'month' in df.columns and 'total_amount' in df.columns:
            monthly_sales = df.groupby('month')['total_amount'].sum()
            axes[0].plot(monthly_sales.index, monthly_sales.values,
                        color=VIZ_CONFIG["colors"]["primary"],
                        marker='o', linewidth=2)
            axes[0].set_title('Monthly Sales Trend',
                            fontsize=VIZ_CONFIG["font"]["title_size"])
            axes[0].set_xlabel('Month', fontsize=VIZ_CONFIG["font"]["label_size"])
            axes[0].set_ylabel('Total Sales', fontsize=VIZ_CONFIG["font"]["label_size"])
            axes[0].grid(True, alpha=0.3)
        
        if 'total_amount' in df.columns:
            axes[1].hist(df['total_amount'], bins=30,
                        color=VIZ_CONFIG["colors"]["secondary"],
                        alpha=0.7, edgecolor='black')
            axes[1].set_title('Sales Distribution',
                            fontsize=VIZ_CONFIG["font"]["title_size"])
            axes[1].set_xlabel('Sales Amount', fontsize=VIZ_CONFIG["font"]["label_size"])
            axes[1].set_ylabel('Frequency', fontsize=VIZ_CONFIG["font"]["label_size"])
        
        if VIZ_CONFIG["figure"]["tight_layout"]:
            plt.tight_layout()
        
        os.makedirs(OUTPUT_CONFIG["save_directory"], exist_ok=True)
        viz_path = os.path.join(OUTPUT_CONFIG["save_directory"], "sales_visualizations.png")
        plt.savefig(viz_path, dpi=VIZ_CONFIG["figure"]["dpi"], bbox_inches='tight')
        plt.close()
        print(f"Visualizations saved to: {viz_path}")
        return True
        
    except Exception as e:
        print(f"Error creating visualizations: {str(e)}")
        plt.close()
        return False


def create_sample_data() -> pd.DataFrame:
    """Create sample sales data for testing."""
    np.random.seed(42)
    n_samples = 1000
    
    dates = pd.date_range(start='2023-01-01', end='2023-12-31', periods=n_samples)
    product_ids = np.random.randint(1, 50, size=n_samples)
    quantities = np.random.randint(1, 10, size=n_samples)
    unit_prices = np.random.uniform(10, 100, size=n_samples)
    
    quantities_with_outliers = quantities.copy()
    quantities_with_outliers[::100] = np.random.randint(50, 100, size=10)
    
    df = pd.DataFrame({
        'date': dates,
        'product_id': product_ids,
        'quantity': quantities_with_outliers,
        'unit_price': unit_prices,
        'total_amount': quantities_with_outliers * unit_prices
    })
    
    return df


def main():
    """Main analysis workflow with comprehensive error handling."""
    try:
        print("=" * 60)
        print("Starting Sales Data Analysis")
        print("=" * 60)
        
        print("\n[1/6] Creating sample data...")
        df = create_sample_data()
        
        print("\n[2/6] Preprocessing data...")
        try:
            processed_df = preprocess_data(df)
            print("Data preprocessing completed successfully")
        except Exception as e:
            print(f"Data preprocessing failed: {str(e)}")
            return
        
        print("\n[3/6] Cleaning data...")
        try:
            cleaned_df, cleaning_stats = clean_sales_data(processed_df)
            print("Data cleaning completed:")
            for col, stats in cleaning_stats.items():
                print(f"  - {col}: {stats['outliers_count']} outliers removed ({stats['outliers_percentage']:.2f}%)")
        except Exception as e:
            print(f"Data cleaning failed: {str(e)}")
            return
        
        print("\n[4/6] Calculating statistics...")
        try:
            stats = basic_statistics(cleaned_df)
            print("Basic statistics:")
            print(f"  - Total records: {stats['total_records']}")
            print(f"  - Total sales: {stats['total_sales']:.2f}")
            print(f"  - Average order value: {stats['average_order_value']:.2f}")
        except Exception as e:
            print(f"Statistics calculation failed: {str(e)}")
            return
        
        print("\n[5/6] Saving analysis results...")
        results = {
            "basic_stats": stats,
            "cleaning_stats": cleaning_stats
        }
        save_success = save_analysis_results(results)
        if not save_success:
            print("Warning: Could not save analysis results")
        
        print("\n[6/6] Creating visualizations...")
        viz_success = create_sales_visualizations(cleaned_df)
        if not viz_success:
            print("Warning: Could not create visualizations")
        
        print("\n" + "=" * 60)
        print("Analysis completed successfully!")
        print("=" * 60)
        
    except Exception as e:
        print(f"\nFatal error during analysis: {str(e)}")
        raise


if __name__ == "__main__":
    main()