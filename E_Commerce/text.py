
## Data Files

### 1. Raw Data
**File Name:** `Dataset for Data Analytics.xlsx`  
**Format:** `.xlsx` (Excel)  
**Location:** `data/raw/`  
**Description:** Original dataset containing 1,200 orders with 14 columns  
**Size:** ~200 KB  
**Columns:**
| Column Name | Data Type | Description |
|-------------|-----------|-------------|
| OrderID | Object | Unique order identifier |
| Date | Datetime | Order date |
| CustomerID | Object | Customer identifier |
| Product | Object | Product category |
| Quantity | Integer | Number of items ordered |
| UnitPrice | Float | Price per unit |
| ShippingAddress | Object | Shipping address |
| PaymentMethod | Object | Payment method |
| OrderStatus | Object | Order status |
| TrackingNumber | Object | Tracking number |
| ItemsInCart | Integer | Total items in cart |
| CouponCode | Object | Coupon code applied |
| ReferralSource | Object | Customer referral source |
| TotalPrice | Float | Total order price |

### 2. Cleaned Data
**File Name:** `cleaned_dataset.csv`  
**Format:** `.csv` (CSV)  
**Location:** `data/processed/`  
**Description:** Cleaned dataset with no missing values and engineered features  
**Size:** ~150 KB  
**Shape:** (1200, 22)  
**Features:** Original columns + 7 engineered features

### 3. Encoded Data
**File Name:** `encoded_dataset_model_ready.csv`  
**Format:** `.csv` (CSV)  
**Location:** `data/processed/`  
**Description:** ML-ready dataset with one-hot encoding  
**Size:** ~200 KB  
**Shape:** (1200, 43)  
**Encoding:** One-hot encoded categorical variables

## Source Code Files

### 1. data_cleaning.py
```python
# src/data_cleaning.py

import pandas as pd
import numpy as np
from typing import Tuple, Optional

class DataCleaner:
    """
    Class for cleaning e-commerce dataset
    """
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize DataCleaner with dataset
        
        Parameters:
        -----------
        data : pd.DataFrame
            Raw dataset to clean
        """
        self.data = data.copy()
        self.cleaning_log = []
        
    def handle_missing_values(self) -> pd.DataFrame:
        """
        Handle missing values using rule-based imputation
        
        Returns:
        --------
        pd.DataFrame: Data with handled missing values
        """
        # Check for missing values
        missing_pct = (self.data.isna().sum() / len(self.data) * 100).sort_values(ascending=False)
        missing_pct = missing_pct[missing_pct > 0]
        
        # Rule-based imputation for CouponCode (MNAR)
        if 'CouponCode' in self.data.columns:
            self.data['CouponCode'] = self.data['CouponCode'].fillna('No Coupon')
            self.cleaning_log.append(f"Filled {self.data['CouponCode'].isna().sum()} missing values in CouponCode")
        
        self.cleaning_log.append(f"Total missing values remaining: {self.data.isna().sum().sum()}")
        return self.data
    
    def detect_outliers(self, columns: list) -> dict:
        """
        Detect outliers using IQR method
        
        Parameters:
        -----------
        columns : list
            List of column names to check for outliers
            
        Returns:
        --------
        dict: Dictionary with outlier information
        """
        outlier_info = {}
        
        for col in columns:
            Q1 = self.data[col].quantile(0.25)
            Q3 = self.data[col].quantile(0.75)
            IQR = Q3 - Q1
            
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            
            outliers = self.data[(self.data[col] < lower_bound) | 
                                (self.data[col] > upper_bound)]
            
            outlier_info[col] = {
                'count': len(outliers),
                'indices': outliers.index.tolist(),
                'lower_bound': lower_bound,
                'upper_bound': upper_bound
            }
            
            self.cleaning_log.append(f"{col}: {len(outliers)} outliers found")
        
        return outlier_info
    
    def handle_outliers(self, columns: list, method: str = 'clip') -> pd.DataFrame:
        """
        Handle outliers using specified method
        
        Parameters:
        -----------
        columns : list
            List of column names to handle outliers
        method : str
            Method to handle outliers ('clip' or 'remove')
            
        Returns:
        --------
        pd.DataFrame: Data with handled outliers
        """
        if method == 'clip':
            for col in columns:
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                self.data[col] = self.data[col].clip(lower_bound, upper_bound)
                self.cleaning_log.append(f"Clipped outliers in {col}")
                
        elif method == 'remove':
            for col in columns:
                Q1 = self.data[col].quantile(0.25)
                Q3 = self.data[col].quantile(0.75)
                IQR = Q3 - Q1
                
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                
                self.data = self.data[(self.data[col] >= lower_bound) & 
                                     (self.data[col] <= upper_bound)]
                self.cleaning_log.append(f"Removed outliers from {col}")
        
        return self.data
    
    def clean(self) -> Tuple[pd.DataFrame, list]:
        """
        Execute complete cleaning pipeline
        
        Returns:
        --------
        Tuple[pd.DataFrame, list]: Cleaned data and cleaning log
        """
        self.data = self.handle_missing_values()
        
        # Detect outliers in numerical columns
        num_cols = self.data.select_dtypes(include=np.number).columns.tolist()
        outlier_info = self.detect_outliers(num_cols)
        
        # Handle outliers
        self.data = self.handle_outliers(num_cols, method='clip')
        
        return self.data, self.cleaning_log
    
    def get_cleaning_summary(self) -> dict:
        """
        Get summary of cleaning operations
        
        Returns:
        --------
        dict: Summary statistics
        """
        summary = {
            'total_rows': len(self.data),
            'total_columns': len(self.data.columns),
            'missing_values': self.data.isna().sum().sum(),
            'cleaning_steps': len(self.cleaning_log),
            'operations': self.cleaning_log
        }
        return summary

def clean_dataset(df: pd.DataFrame) -> Tuple[pd.DataFrame, list]:
    """
    Convenience function to clean dataset
    
    Parameters:
    -----------
    df : pd.DataFrame
        Raw dataset
        
    Returns:
    --------
    Tuple[pd.DataFrame, list]: Cleaned data and cleaning log
    """
    cleaner = DataCleaner(df)
    return cleaner.clean()