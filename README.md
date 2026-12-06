# handcrafted-ml-playground
In this repository, I'll be exploring different ML models, building them myself by hand, and trying to understand how more complex models work.

## My environment
I'm coding on Windows OS, but under WSL (Windows Subsystem for Linux), so that I can code on VSCode with a Linux terminal.

## Start virtual environment

### Create
To create the virtual environment, tap in the Linux terminal:
```
python3 -m venv .hmlp
```

-> You must see the folder ```.hmlp``` when executing the command ```ls -al``` in your terminal.

### Activate
To activate your virtual environment, tap:
```
source ./.hmlp/bin/activate
```

-> You must see the line ```(.hmlp)<your-computer>:~/handcrafted-ml-playground$``` now.

### Install all required dependencies

To install all the required dependencies on your virtual environment, tap in the Linux terminal:
```
pip install -r requirements.txt
```