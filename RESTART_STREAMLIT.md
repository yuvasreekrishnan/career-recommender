# How to Fix Streamlit Import Error

## The Problem
Streamlit may have cached an old version of the `resume_parser` module when it failed to import. Even though the packages are now installed, Streamlit is still using the cached (failed) import.

## Solution - Complete Restart

### Step 1: Stop Streamlit
- Find the terminal/command prompt where Streamlit is running
- Press `Ctrl+C` to stop it
- Make sure it's completely stopped (you should see the command prompt again)

### Step 2: Clear Python Cache
Run these commands to clear any cached Python files:
```bash
# Windows PowerShell
Get-ChildItem -Path src -Filter "*.pyc" -Recurse | Remove-Item -Force
Get-ChildItem -Path src -Filter "__pycache__" -Recurse -Directory | Remove-Item -Recurse -Force

# Or manually delete the __pycache__ folders in src/
```

### Step 3: Verify Packages Are Installed
```bash
python -m pip list | findstr -i "pdf"
```
You should see:
- pdfplumber
- PyPDF2

If not, install them:
```bash
python -m pip install pdfplumber PyPDF2
```

### Step 4: Test the Import
```bash
python -c "import sys; sys.path.insert(0, 'src'); from resume_parser import parse_resume; print('SUCCESS')"
```
This should print "SUCCESS" without errors.

### Step 5: Restart Streamlit
```bash
python -m streamlit run src/app.py
```

### Step 6: Test Resume Upload
- Open the app in your browser
- Try uploading a PDF resume
- It should work now!

## Alternative: Force Streamlit to Reload

If the above doesn't work, you can force Streamlit to reload by:

1. Stop Streamlit
2. Delete the `.streamlit` cache folder (if it exists):
   ```bash
   Remove-Item -Recurse -Force $env:USERPROFILE\.streamlit\cache
   ```
3. Restart Streamlit

## Still Having Issues?

If you're still seeing the error after following these steps, the error message will now include more diagnostic information. Share that information and we can debug further.


