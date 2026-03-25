import sys
import os

# Añade el directorio actual al path
sys.path.insert(0, os.path.dirname(__file__))

# CPanel Passenger WSGI busca por defecto el objeto 'application'
from app import app as application
