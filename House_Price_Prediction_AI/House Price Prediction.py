# --------------------------------------------------
# AI MINI PROJECT: House Price Prediction with GUI (INR)
# --------------------------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tkinter import *
from tkinter import messagebox, ttk
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# -----------------------------
# Step 1: Load and Prepare Data
# -----------------------------
# Sample dataset — replace with your CSV if available
data = pd.DataFrame({
    'area': [1200, 1500, 1800, 2400, 3000, 3500, 4000, 4100, 4200, 5000],
    'bedrooms': [2, 3, 3, 4, 4, 5, 5, 5, 6, 6],
    'bathrooms': [1, 2, 2, 3, 3, 4, 4, 5, 5, 6],
    'location': [1, 1, 2, 2, 3, 3, 4, 4, 4, 5],  # Encoded example for locations
    'furnishing': [0, 1, 0, 2, 1, 2, 0, 1, 2, 1],  # 0=Unfurnished, 1=Semi, 2=Fully
    'price': [1800000, 2200000, 2700000, 3500000, 4100000, 4800000, 5200000, 5700000, 6200000, 7000000]
})

# Features and target
X = data[['area', 'bedrooms', 'bathrooms', 'location', 'furnishing']]
y = data['price']

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Linear Regression model
model = LinearRegression()
model.fit(X_train, y_train)
accuracy = r2_score(y_test, model.predict(X_test))

# -----------------------------
# Step 2: Tkinter GUI Setup
# -----------------------------
root = Tk()
root.title("🏠 House Price Prediction (AI Model)")
root.geometry("480x580")
root.config(bg="#e8f4f8")

Label(root, text="🏡 HOUSE PRICE PREDICTION SYSTEM", font=("Helvetica", 16, "bold"), bg="#e8f4f8", fg="#2c3e50").pack(pady=10)

# --- Input Fields ---
frame = Frame(root, bg="#e8f4f8")
frame.pack(pady=10)

Label(frame, text="Area (sq.ft):", bg="#e8f4f8", font=("Helvetica", 12)).grid(row=0, column=0, sticky="w", pady=5)
area_entry = Entry(frame, width=25)
area_entry.grid(row=0, column=1, pady=5)

Label(frame, text="Bedrooms:", bg="#e8f4f8", font=("Helvetica", 12)).grid(row=1, column=0, sticky="w", pady=5)
bed_entry = Entry(frame, width=25)
bed_entry.grid(row=1, column=1, pady=5)

Label(frame, text="Bathrooms:", bg="#e8f4f8", font=("Helvetica", 12)).grid(row=2, column=0, sticky="w", pady=5)
bath_entry = Entry(frame, width=25)
bath_entry.grid(row=2, column=1, pady=5)

Label(frame, text="Location:", bg="#e8f4f8", font=("Helvetica", 12)).grid(row=3, column=0, sticky="w", pady=5)
location_combo = ttk.Combobox(frame, values=["City Center", "Suburban", "Near Highway", "Residential", "Outskirts"], width=22)
location_combo.grid(row=3, column=1, pady=5)
location_combo.current(0)

Label(frame, text="Furnishing:", bg="#e8f4f8", font=("Helvetica", 12)).grid(row=4, column=0, sticky="w", pady=5)
furnish_combo = ttk.Combobox(frame, values=["Unfurnished", "Semi-Furnished", "Fully-Furnished"], width=22)
furnish_combo.grid(row=4, column=1, pady=5)
furnish_combo.current(0)

# Result label
result_label = Label(root, text="", font=("Helvetica", 13, "bold"), bg="#e8f4f8", fg="#1e8449")
result_label.pack(pady=20)

# -----------------------------
# Step 3: Functionalities
# -----------------------------
def predict_price():
    try:
        area = float(area_entry.get())
        bedrooms = int(bed_entry.get())
        bathrooms = int(bath_entry.get())
        location = location_combo.current() + 1
        furnishing = furnish_combo.current()

        input_data = np.array([[area, bedrooms, bathrooms, location, furnishing]])
        predicted_price = model.predict(input_data)[0]

        result_label.config(text=f"🏠 Estimated Price: ₹{predicted_price:,.0f}")
    except ValueError:
        messagebox.showerror("Input Error", "Please enter valid numbers.")

def show_accuracy():
    messagebox.showinfo("Model Accuracy", f"✅ Model R² Score: {accuracy*100:.2f}%")

def show_plot():
    plt.figure(figsize=(6,4))
    plt.scatter(data['area'], data['price'], color='royalblue')
    plt.xlabel("Area (sq.ft)")
    plt.ylabel("Price (₹)")
    plt.title("📈 Area vs Price Distribution")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def reset_fields():
    area_entry.delete(0, END)
    bed_entry.delete(0, END)
    bath_entry.delete(0, END)
    location_combo.current(0)
    furnish_combo.current(0)
    result_label.config(text="")

def show_model_info():
    messagebox.showinfo(
        "Model Info",
        "This model uses Linear Regression trained on sample housing data.\n\n"
        "Features Used:\n• Area\n• Bedrooms\n• Bathrooms\n• Location\n• Furnishing Type\n\n"
        "Algorithm: Linear Regression (Supervised ML)"
    )

# -----------------------------
# Step 4: Buttons
# -----------------------------
Button(root, text="🔮 Predict Price", command=predict_price, bg="#3498db", fg="white", font=("Helvetica", 11, "bold"), width=20).pack(pady=6)
Button(root, text="📊 Show Accuracy", command=show_accuracy, bg="#27ae60", fg="white", font=("Helvetica", 11, "bold"), width=20).pack(pady=6)
Button(root, text="📈 Show Price Plot", command=show_plot, bg="#f39c12", fg="white", font=("Helvetica", 11, "bold"), width=20).pack(pady=6)
Button(root, text="ℹ️ Model Info", command=show_model_info, bg="#9b59b6", fg="white", font=("Helvetica", 11, "bold"), width=20).pack(pady=6)
Button(root, text="🔁 Reset Fields", command=reset_fields, bg="#16a085", fg="white", font=("Helvetica", 11, "bold"), width=20).pack(pady=6)
Button(root, text="❌ Exit", command=root.destroy, bg="#e74c3c", fg="white", font=("Helvetica", 11, "bold"), width=20).pack(pady=10)

root.mainloop()
