from flask import Flask, request, render_template
import joblib
import numpy as np
import pandas as pd

app = Flask(__name__)

try:
    # Carga el modelo de Regresión Logística y el StandardScaler
    modelo_cargado = joblib.load('modelo_regresion_logistica.pkl')
    scaler_cargado = joblib.load('scaler.pkl')
    print("Modelos cargados exitosamente.")
except Exception as e:
    print(f"Error al cargar los modelos: {e}")
    # Si la carga falla, la app podría fallar
    modelo_cargado = None
    scaler_cargado = None

@app.route('/', methods=['GET', 'POST'])
def index():
    prediccion_texto = ""
    probabilidad_compra = ""
    error = ""

    if request.method == 'POST':
        if modelo_cargado is None or scaler_cargado is None:
            error = "Error interno: El modelo o el escalador no se han cargado correctamente."
        else:
            try:
                edad = float(request.form['edad'])
                salario = float(request.form['salario'])
                
                # Preparar y escalar los datos
                # El modelo espera un array 2D con las características [Edad, Salario Estimado]
                nuevo_cliente = np.array([[edad, salario]])
                
                datos_escalados = scaler_cargado.transform(nuevo_cliente)
                
                prediccion = modelo_cargado.predict(datos_escalados)[0]
                probabilidad = modelo_cargado.predict_proba(datos_escalados)[0][1] # Probabilidad de clase 1 ('Comprará')
                
                if prediccion == 1:
                    prediccion_texto = "SÍ COMPRARÁ"
                else:
                    prediccion_texto = "NO COMPRARÁ"
                
                probabilidad_compra = f"{probabilidad * 100:.2f}%"

            except ValueError:
                error = "Por favor, ingrese valores numéricos válidos para Edad y Salario."
            except Exception as e:
                error = f"Ocurrió un error durante la predicción: {e}"

    return render_template(
        'index.html',
        prediccion=prediccion_texto,
        probabilidad=probabilidad_compra,
        error=error
    )

if __name__ == '__main__':
    app.run(debug=True) 