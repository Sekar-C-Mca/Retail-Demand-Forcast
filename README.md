# ARIMA Forecasting Application

A comprehensive ARIMA (AutoRegressive Integrated Moving Average) time series forecasting application built with Streamlit. This application supports flexible data formats and provides advanced forecasting capabilities for any time series data.

## 🌟 Features

- **ARIMA & SARIMA Models**: Advanced time series forecasting with customizable parameters
- **Flexible Data Support**: Works with CSV and Excel files of any time frequency
- **Interactive UI**: Clean, modern interface for data upload and model configuration
- **Real-time Visualization**: Interactive charts and forecast visualizations
- **Smart Column Selection**: Automatically handles files with multiple columns
- **Universal Time Series**: Supports daily, weekly, monthly, quarterly, or irregular data
- **Model Analysis**: Detailed model summaries and forecast statistics

## 📋 Prerequisites

Before setting up the project, ensure you have:

- **Python 3.8 or higher** (Python 3.9+ recommended)
- **pip package manager** (usually comes with Python)
- **Git** (for cloning the repository)

### System Requirements:
- **Operating System**: Windows, macOS, or Linux
- **RAM**: Minimum 4GB (8GB recommended)
- **Storage**: At least 1GB free space
- **Internet**: Required for downloading dependencies

## 🚀 Complete Setup Guide

### Step 1: Download/Clone the Project

**Option A: Download ZIP**
1. Download the project ZIP file
2. Extract it to your desired location
3. Open terminal/command prompt in the project folder

**Option B: Clone with Git**
```bash
git clone <repository-url>
cd Demand-Forecasting-main
```

### Step 2: Create Virtual Environment

**For Linux/macOS:**
```bash
# Install python3-venv if not already installed
sudo apt install python3-venv  # Ubuntu/Debian
# or
brew install python3-venv      # macOS with Homebrew

# Create virtual environment
python3 -m venv arima_env

# Activate virtual environment
source arima_env/bin/activate
```

**For Windows:**
```bash
# Create virtual environment
python -m venv arima_env

# Activate virtual environment
arima_env\Scripts\activate
```

### Step 3: Install Dependencies

```bash
# Make sure virtual environment is activated
# You should see (arima_env) in your terminal prompt

# Install all required packages
pip install -r requirements.txt
```

### Step 4: Verify Installation

```bash
# Check if Streamlit is installed correctly
streamlit --version

# Check if all packages are installed
pip list
```

## 🎯 How to Run the Application

### Option 1: Basic ARIMA App (Recommended for beginners)
```bash
# Make sure you're in the project directory and virtual environment is activated
streamlit run arima_app.py
```

### Option 2: Advanced ARIMA App (Enhanced UI)
```bash
# Make sure you're in the project directory and virtual environment is activated
streamlit run test.py
```

### Access the Application
- **Local URL**: `http://localhost:8501`
- **Network URL**: `http://192.168.x.x:8501` (for access from other devices)

## 📊 Sample Data

The project includes sample data files for testing:

- **`perrin-freres-monthly-champagne-.csv`** - Monthly champagne sales data (CSV format)
- **`sample_data.xlsx`** - Sample time series data (Excel format)

## 🎮 How to Use the Application

### 1. Upload Your Data
- Click "Browse files" or drag and drop your CSV/Excel file
- Supported formats: `.csv`, `.xlsx`
- Your file can have any number of columns

### 2. Select Columns
- The app will show all available columns
- Select the column containing dates/timestamps
- Select the column containing values to forecast

### 3. Configure ARIMA Parameters
- **AR(p) Order**: Autoregressive order (0-5)
- **Differencing (d)**: Differencing order (0-2)
- **MA(q) Order**: Moving average order (0-5)
- **Seasonal Parameters**: For seasonal data (P, D, Q, M)

### 4. Generate Forecast
- Click "Train Model" button
- Wait for the model to train (you'll see progress indicators)
- View the forecast results and statistics

## 📁 Project Structure

```
├── arima_app.py                 # Basic ARIMA Streamlit app (recommended)
├── test.py                      # Advanced ARIMA Streamlit app with enhanced UI
├── requirements.txt             # Python dependencies
├── perrin-freres-monthly-champagne-.csv  # Sample CSV data
├── sample_data.xlsx             # Sample Excel data
├── About.jpg                    # Application logo
├── arima_env/                   # Virtual environment (created during setup)
└── README.md                    # This documentation file
```

## 🔧 Dependencies

The application requires the following Python packages:

- **streamlit>=1.27.0** - Web application framework
- **pandas>=1.5.3** - Data manipulation and analysis
- **numpy>=1.24.3** - Numerical computing
- **matplotlib>=3.7.1** - Plotting library
- **statsmodels>=0.14.0** - Statistical models (ARIMA)
- **python-dateutil>=2.8.2** - Date utilities
- **scikit-learn>=1.3.0** - Machine learning library
- **plotly>=5.15.0** - Interactive plotting
- **openpyxl>=3.1.0** - Excel file support

## 🛠️ Troubleshooting

### Common Issues and Solutions:

**1. "Command not found: streamlit"**
```bash
# Make sure virtual environment is activated
source arima_env/bin/activate  # Linux/macOS
# or
arima_env\Scripts\activate     # Windows

# Reinstall streamlit
pip install streamlit
```

**2. "Permission denied" errors**
```bash
# On Linux/macOS, you might need sudo for system-wide installations
sudo apt install python3-venv
```

**3. "Module not found" errors**
```bash
# Reinstall all dependencies
pip install -r requirements.txt --force-reinstall
```

**4. Port 8501 already in use**
```bash
# Kill existing Streamlit processes
pkill -f streamlit  # Linux/macOS
# or
taskkill /f /im streamlit.exe  # Windows

# Or run on a different port
streamlit run arima_app.py --server.port 8502
```

**5. Virtual environment issues**
```bash
# Delete and recreate virtual environment
rm -rf arima_env  # Linux/macOS
# or
rmdir /s arima_env  # Windows

# Then follow Step 2 again
```

**6. "externally-managed-environment" error**
```bash
# This happens on newer Python versions - use virtual environment
python3 -m venv arima_env
source arima_env/bin/activate
pip install -r requirements.txt
```

## 📈 Data Format Requirements

Your data files should contain:
- **Date/Time Column**: Any date format (YYYY-MM-DD, MM/DD/YYYY, etc.)
- **Value Column**: Numeric values to forecast
- **No empty rows**: Clean data without completely empty rows

### Supported Time Frequencies:
- ✅ Daily data (stock prices, daily sales)
- ✅ Weekly data (weekly reports)
- ✅ Monthly data (monthly sales)
- ✅ Quarterly data (quarterly earnings)
- ✅ Irregular intervals (custom time series)

## 🎯 Tips for Best Results

1. **Data Quality**: Ensure your data is clean and complete
2. **Sufficient Data**: At least 20-30 data points for reliable forecasts
3. **Parameter Tuning**: Start with default parameters and adjust based on results
4. **Seasonal Data**: Use seasonal parameters (P, D, Q) for data with seasonal patterns
5. **Regular Updates**: Re-train models with new data for better accuracy

## 🚀 Quick Start Commands

```bash
# Complete setup in one go (Linux/macOS)
git clone <repository-url>
cd Demand-Forecasting-main
python3 -m venv arima_env
source arima_env/bin/activate
pip install -r requirements.txt
streamlit run arima_app.py
```

```bash
# Complete setup in one go (Windows)
git clone <repository-url>
cd Demand-Forecasting-main
python -m venv arima_env
arima_env\Scripts\activate
pip install -r requirements.txt
streamlit run arima_app.py
```

## 🔄 Daily Usage

### Starting the Application:
```bash
# Navigate to project directory
cd /path/to/Demand-Forecasting-main

# Activate virtual environment
source arima_env/bin/activate  # Linux/macOS
# or
arima_env\Scripts\activate     # Windows

# Run the application
streamlit run arima_app.py
```

### Stopping the Application:
- Press `Ctrl+C` in the terminal
- Or close the terminal window

## 📞 Support

If you encounter any issues:
1. Check the troubleshooting section above
2. Ensure all prerequisites are met
3. Verify your data format is correct
4. Check that the virtual environment is activated
5. Make sure all dependencies are installed correctly

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

**Happy Forecasting! 🎉**

Start your time series forecasting journey with this powerful ARIMA application. Upload your data, configure parameters, and get accurate predictions for your business or research needs.