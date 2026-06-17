# Project 2: Data Classification Using AI

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import classification_report, confusion_matrix


iris = load_iris()
X = iris.data      
y = iris.target    

print("=" * 55)
print("   Project 2: Data Classification Using AI")
print("=" * 55)
print(f"\n📊 Dataset Shape     : {X.shape}")
print(f"🌸 Classes           : {iris.target_names}")
print(f"📐 Features          : {iris.feature_names}")


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, shuffle=True
)
print(f"\n✂️  Training Samples  : {len(X_train)}")
print(f"🔒 Testing Samples   : {len(X_test)}")

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)
print("\n⚖️  Feature scaling applied (StandardScaler)")

model = KNeighborsClassifier(n_neighbors=5)
model.fit(X_train, y_train)
print("🤖 KNN model trained  (K=5)")

predictions = model.predict(X_test)

print("\n" + "=" * 55)
print("   OUTPUT VALIDATION")
print("=" * 55)

print("\n📋 Confusion Matrix:")
print(confusion_matrix(y_test, predictions))
print("   Rows = Actual | Columns = Predicted")
print("   Classes: Setosa | Versicolor | Virginica")

print("\n📈 Classification Report:")
print(classification_report(
    y_test, predictions, target_names=iris.target_names
))