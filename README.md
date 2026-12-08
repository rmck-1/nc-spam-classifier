# Credit
This project uses the SMS Spam Collection dataset, introduced by Almeida, T. and Hidalgo, J.

_Almeida, T. & Hidalgo, J. (2011). SMS Spam Collection [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5CC84._

# Note
This project requires python. If this is not already installed please follow official documentation for installing this: https://www.python.org/downloads/.<br> 
Depending on operating system the below commands may need you to use ```python3``` rather than ```python```.

# Step One - Clone and Set-up Environment
1. Create new directory where you want the project to be saved
2. ```git clone https://github.com/rmck-1/nc-spam-classifier.git```
3. Navigate to project root in terminal
4. ```python -m venv .venv```
5. ```source .venv/bin/activate```
6. ```pip install -r requirements.txt```

# Step Two - Download dataset
1. ```python src/ingest.py```