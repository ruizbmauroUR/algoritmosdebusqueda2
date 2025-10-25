import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

# Inicializar variables de sesión
if 'uploaded_name' not in st.session_state:
    st.session_state.uploaded_name = None
if 'data_sources' not in st.session_state:
    st.session_state.data_sources = 1
if 'model' not in st.session_state:
    st.session_state.model = None
if 'scaler' not in st.session_state:
    st.session_state.scaler = None
if 'model_trained' not in st.session_state:
    st.session_state.model_trained = False
if 'prediction_made' not in st.session_state:
    st.session_state.prediction_made = False
if 'prediction_x' not in st.session_state:
    st.session_state.prediction_x = None
if 'prediction_y' not in st.session_state:
    st.session_state.prediction_y = None

# Título y descripción
st.title("Predicción con Regresión Lineal Simple: Gasto en Entretenimiento en Función del Ingreso")
st.write("Aplicación interactiva para entrenar un modelo de regresión lineal y visualizar las predicciones.")
st.write("Selecciona la variable dependiente (Y) y la variable independiente (X).")

# Cargar datos
st.subheader("1️⃣ Cargar datos")
# Usar un key único que cambie al reiniciar
uploader_key = f"main_file_{st.session_state.get('reset_counter', 0)}"
uploaded_file = st.file_uploader("Sube un archivo CSV con tus datos", type=["csv"], key=uploader_key)

if uploaded_file is not None:
    # Solo lee y resetea si el archivo cambió 
    if st.session_state.uploaded_name != uploaded_file.name:
        st.session_state.uploaded_name = uploaded_file.name
        st.session_state.data = pd.read_csv(uploaded_file)
        # Reseteos del modelo (SOLO cuando cambia el archivo)
        st.session_state.model = None
        st.session_state.model_trained = False
        st.session_state.prediction_made = False
        st.session_state.prediction_x = None
        st.session_state.prediction_y = None
    
    # Leer datos
    data = st.session_state.data
    st.write("Vista previa de los datos:")
    st.dataframe(data.head())
    
    # Mostrar estadísticas de datos
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total de registros", len(data))
    with col2:
        st.metric("Total de columnas", len(data.columns))
    with col3:
        st.metric("Fuentes de datos", st.session_state.get('data_sources', 1))

    # Opción para añadir más datos
    st.subheader("Añadir más datos")
    additional_file = st.file_uploader("Sube otro archivo CSV para añadir datos", type=["csv"], key=f"additional_file_{st.session_state.get('reset_counter', 0)}")
    
    if additional_file is not None:
        # Solo procesar si es un archivo nuevo
        if not hasattr(st.session_state, 'last_processed_file') or st.session_state.last_processed_file != additional_file.name:
            try:
                # Leer datos adicionales
                new_data = pd.read_csv(additional_file)
                
                # Verificar que tenga las mismas columnas
                if list(new_data.columns) == list(data.columns):
                    # Combinar datos
                    combined_data = pd.concat([data, new_data], ignore_index=True)
                    st.session_state.data = combined_data
                    
                    # Actualizar contador de fuentes
                    if 'data_sources' not in st.session_state:
                        st.session_state.data_sources = 1
                    st.session_state.data_sources += 1
                    st.session_state.last_processed_file = additional_file.name
                    
                    # Resetear modelo por nuevos datos
                    st.session_state.model = None
                    st.session_state.model_trained = False
                    st.session_state.prediction_made = False
                    st.session_state.prediction_x = None
                    st.session_state.prediction_y = None
                    
                    st.success(f"Datos añadidos exitosamente!")
                    
                    # Actualizar data para mostrar
                    data = combined_data
                    
                else:
                    st.error("El archivo debe tener las mismas columnas que el archivo original.")
                    st.write(f"Columnas esperadas: {list(data.columns)}")
                    st.write(f"Columnas del nuevo archivo: {list(new_data.columns)}")
                    
            except Exception as e:
                st.error(f"Error al procesar el archivo: {str(e)}")

    # Seleccionar columnas
    columnas = data.columns.tolist()
    x_col = st.selectbox("Selecciona la variable independiente (X)", columnas, key="x_col")
    y_col = st.selectbox("Selecciona la variable dependiente (Y)", columnas, key="y_col")

    # Entrenamiento del modelo
    if st.button("Entrenar Modelo"):
        try:
            X = data[x_col].values.reshape(-1, 1) #Convierte en un array de una sola columna
            y = data[y_col].values
            
            # Dividir datos en entrenamiento y prueba
            X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)
            
            # Entrenar modelo 
            model = LinearRegression()
            model.fit(X_train, y_train)
            
            # Guardar modelo
            st.session_state.model = model
            st.session_state.model_trained = True
            
            # Calcular métricas en datos de prueba
            y_pred_test = model.predict(X_test)
            r2_test = r2_score(y_test, y_pred_test)
            
            st.success("Modelo entrenado correctamente!")
            st.info(f"R² en datos de prueba: {r2_test:.4f}")
            
        except Exception as e:
            st.error(f"Error al entrenar el modelo: {str(e)}")

    # Mostrar ecuación
    if st.session_state.model_trained and st.session_state.model is not None:
        st.subheader("2️⃣ Ecuación del Modelo")
        beta_0 = st.session_state.model.intercept_
        beta_1 = st.session_state.model.coef_[0]
        st.latex(f"Y = {beta_0:.4f} + {beta_1:.4f} \\cdot X")

    # Calcular el R²
    if st.session_state.model_trained and st.session_state.model is not None:
        X = data[x_col].values.reshape(-1, 1)
        y = data[y_col].values
        y_pred = st.session_state.model.predict(X)
        
        r2 = r2_score(y, y_pred)

    # Opción A: Usar st.metric para un formato destacado
    if st.session_state.model_trained and st.session_state.model is not None:
        st.metric("R² (Coeficiente de determinación)", f"{r2:.4f}")

    # Opción B: Usar st.write para texto simple
    if st.session_state.model_trained and st.session_state.model is not None:
        st.write(f"R² = {r2:.4f}")
        if r2 >= 0.8:
            st.write("Excelente ajuste del modelo")
        elif r2 >= 0.6:
            st.write("Buen ajuste del modelo")
        else:
            st.write("Ajuste moderado del modelo - Prueba con más datos o variables diferentes")

    # Opción C: Usar st.latex para una visualización matemática
    if st.session_state.model_trained and st.session_state.model is not None:
        st.write("**Interpretación matemática:**")
        st.latex(f"\\beta_0 = {beta_0:.4f}")
        st.latex(f"\\beta_1 = {beta_1:.4f}")
        st.latex(f"\\text{{Por cada unidad de }} {x_col} \\text{{, }} {y_col} \\text{{ cambia en }} {beta_1:.4f} \\text{{ unidades}}")

    # Predicción interactiva
    if st.session_state.model_trained and st.session_state.model is not None:
        st.subheader("3️⃣ Predicción")
        
        # Usar st.form para evitar re-ejecuciones
        with st.form("prediction_form"):
            x_value = st.number_input(
                f"Ingresa un valor de {x_col}:",
                min_value=float(data[x_col].min()),
                max_value=float(data[x_col].max()) * 2,
                value=float(data[x_col].mean())
            )
            
            col1, col2 = st.columns(2)
            with col1:
                predict_submitted = st.form_submit_button("Predecir")
            with col2:
                clear_submitted = st.form_submit_button("Subir nuevos datos (Reiniciar)")
        
        # Procesar predicción
        if predict_submitted:
            y_predicted = st.session_state.model.predict([[x_value]])[0]
            st.session_state.prediction_x = x_value
            st.session_state.prediction_y = y_predicted
            st.session_state.prediction_made = True
        
        # Reiniciar sesión completa
        if clear_submitted:
            # Limpiar TODAS las variables de sesión completamente
            st.session_state.clear()
            
            # Reinicializar solo las variables básicas
            st.session_state.uploaded_name = None
            st.session_state.data_sources = 1
            st.session_state.model = None
            st.session_state.scaler = None
            st.session_state.model_trained = False
            st.session_state.prediction_made = False
            st.session_state.prediction_x = None
            st.session_state.prediction_y = None
            st.session_state.data = None
            st.session_state.x_col = None
            st.session_state.y_col = None
            st.session_state.reset_counter = 0
            
            # Forzar rerun inmediato
            st.rerun()
        
        # Mostrar resultado siempre que exista
        if st.session_state.prediction_made:
            st.success(f"Valor predicho de {y_col}: **{st.session_state.prediction_y:.4f}**")
            st.info(f"Para el valor {st.session_state.prediction_x} de {x_col}")

    # Generar gráfico
    if st.session_state.model_trained and st.session_state.model is not None:
        st.subheader("4️⃣ Visualización")
        
        # Crear gráfico
        fig, ax = plt.subplots(figsize=(10, 6))
        
        # Puntos de datos reales
        ax.scatter(data[x_col], data[y_col], color='blue', alpha=0.6, label='Datos reales', s=50)
        
        # Crear puntos para la línea de regresión
        x_range = np.linspace(data[x_col].min(), data[x_col].max(), 100)
        y_range = st.session_state.model.predict(x_range.reshape(-1, 1))
        ax.plot(x_range, y_range, color='red', linewidth=2, label='Línea de regresión')
        
        # Si hay predicción, mostrar punto de ubicacion 
        if st.session_state.prediction_made:
            ax.scatter(st.session_state.prediction_x, st.session_state.prediction_y, 
                      color='green', s=100, 
                      label=f'Predicción: ({st.session_state.prediction_x:.2f}, {st.session_state.prediction_y:.4f})', 
                      marker='*', edgecolor='black', linewidth=2)
        
        ax.set_xlabel(x_col)
        ax.set_ylabel(y_col)
        ax.set_title(f'Regresión Lineal: {y_col} vs {x_col}')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # Mostrar gráfico
        st.pyplot(fig)

else:
    st.info("Sube un archivo CSV para continuar.")