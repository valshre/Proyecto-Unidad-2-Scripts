# Proyecto Unidad 2 – Análisis y Modelado de Datos

## Descripción

Este repositorio contiene los scripts desarrollados para el Proyecto Parcial 2 de la Unidad 2. El proyecto se enfoca en la investigación, análisis, limpieza y preparación de tres conjuntos de datos pertenecientes a diferentes áreas: abandono de clientes (Churn), fraude financiero (Fintech Fraud) y consumo energético (Smart Grid Energy).

El trabajo se divide en distintas etapas que permiten conocer las características de cada conjunto de datos, investigar sus variables, identificar problemas de calidad y preparar la información para el entrenamiento y evaluación de modelos de Machine Learning.

## Conjuntos de datos

Se trabaja con tres conjuntos de datos:

| Conjunto de datos | Descripción |
|---|---|
| Churn | Información relacionada con el abandono de clientes. |
| Fintech Fraud | Datos utilizados para el análisis y detección de operaciones fraudulentas. |
| Smart Grid Energy | Información relacionada con el consumo y comportamiento energético. |

## Etapas del proyecto

### 1. Investigación de variables

En esta primera etapa se realiza una investigación sobre las variables que conforman cada conjunto de datos. Se busca conocer su significado, naturaleza, comportamiento esperado y posibles particularidades.

Esta información sirve como referencia para comprender los datos y tomar decisiones durante las siguientes etapas del proyecto.

### 2. Caracterización de datos

Después de investigar las variables, se realiza la caracterización de cada conjunto de datos para conocer su estado inicial.

Se revisan aspectos como:

- Dimensiones de los conjuntos de datos.
- Tipos de variables.
- Distribuciones estadísticas.
- Valores faltantes.
- Valores atípicos.
- Comportamiento de las variables numéricas y categóricas.

### 3. Limpieza de datos

Con base en los resultados de la investigación y caracterización, se realizan los procedimientos necesarios para tratar problemas de calidad en los datos.

Esta etapa contempla la revisión y tratamiento de valores anómalos, inconsistencias y otros problemas identificados, buscando obtener conjuntos de datos preparados para su análisis posterior.

### 4. Reducción de dimensionalidad (PCA)

Se utiliza PCA (Análisis de Componentes Principales) para reducir la dimensionalidad de los conjuntos de datos.

El propósito es representar la información mediante un número menor de componentes, procurando conservar la mayor cantidad posible de variabilidad de los datos originales.

### 5. Entrenamiento y evaluación de modelos

En la última etapa se utilizan los conjuntos de datos preparados para entrenar y evaluar modelos de Machine Learning.

Se analiza el desempeño de los modelos mediante las métricas correspondientes, de acuerdo con las características y objetivos de cada problema.

## Tecnologías y herramientas

- **Python:** lenguaje utilizado para el desarrollo de los scripts.
- **Pandas:** manipulación y procesamiento de datos.
- **NumPy:** operaciones numéricas.
- **Scikit-learn:** procesamiento de datos, PCA y entrenamiento de modelos.
- **Matplotlib y Seaborn:** generación de visualizaciones y análisis gráfico, cuando corresponde.

## Requisitos

Para ejecutar los scripts se necesita:

- Python instalado.
- Las bibliotecas requeridas por cada script.
- Los conjuntos de datos correspondientes.
- Un entorno de desarrollo compatible con Python, como Visual Studio Code.

## Ejecución

1. Clonar el repositorio:

   ```bash
   git clone https://github.com/valshre/Proyecto-Unidad-2-Scripts.git
   ```

2. Acceder a la carpeta:

   ```bash
   cd Proyecto-Unidad-2-Scripts
   ```

3. Instalar las dependencias necesarias según los scripts que se vayan a ejecutar.

4. Colocar los conjuntos de datos en las rutas esperadas por cada script.

5. Ejecutar el archivo correspondiente:

   ```bash
   python nombre_del_script.py
   ```

   Sustituir `nombre_del_script.py` por el nombre del archivo que se desea ejecutar.

**Nota:** Las rutas de acceso a los conjuntos de datos pueden requerir ajustes dependiendo de la ubicación del proyecto. Los archivos de las bases de datos deben estar disponibles localmente para ejecutar los procesos correspondientes.

## Objetivo del proyecto

Desarrollar un proceso de investigación, análisis y preparación de datos que permita trabajar con diferentes conjuntos de información, comprender sus variables, identificar problemas de calidad, realizar las transformaciones necesarias y preparar los datos para el entrenamiento y evaluación de modelos de Machine Learning.

## Autora

**Valeria Hernández Cortés**

Proyecto académico – Unidad 2.
