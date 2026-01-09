# Define variables
VENV := torch_interview_venv
PYTHON := $(VENV)/bin/python
PIP := $(VENV)/bin/pip

# Default target
.PHONY: all
all: create install run test

# Target to create the virtual environment
.PHONY: create
create:
	@echo "Creating virtual environment..."
	python3 -m venv $(VENV)

# Target to install dependencies (depends on create)
.PHONY: install
install: create
	@echo "Installing dependencies..."
	$(PIP) install --upgrade pip
	$(PIP) install -r requirements.txt

# Target to run the solution
.PHONY: run
run:
	@echo "Running the solution..."
	$(PYTHON) main.py

# Target to run unit tests
.PHONY: test
test:
	@echo "Running unit tests..."
	$(PIP) install unittest2
	$(PYTHON) -m unittest test_main.py

# Clean up
.PHONY: clean
clean:
	@echo "Cleaning up..."
	rm -rf $(VENV)
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete

# Help menu
.PHONY: help
help:
	@echo "Available commands:"
	@echo "  make create    - Create the virtual environment"
	@echo "  make install   - Create torch_interview_venv and install dependencies"
	@echo "  make run       - Run the solution script"
	@echo "  make clean     - Remove torch_interview_venv and cache files"