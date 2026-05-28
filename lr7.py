import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import plotly.express as px

df = pd.read_csv('Titanic-Dataset.csv')

# предобработка данных

# Удаление дубликатов
df = df.drop_duplicates()

# проверка пропусков
print(df.isnull().sum())

# заполняем пропуски в возрасте средним значением
df["Age"] = df["Age"].fillna(df["Age"].mean())

# удаляем строки с пропусками в Embarked
df = df.dropna(subset=["Embarked"])

# приведение типов
df["Survived"] = df["Survived"].astype("category")
df["Pclass"] = df["Pclass"].astype("category")
df["Sex"] = df["Sex"].astype("category")
df["Embarked"] = df["Embarked"].astype("category")

                    # ГРАФИКИ SEABORN

# hist/kde

plt.figure()

sns.histplot(df["Age"], kde=True)

plt.title("Распределение возраста пассажиров")
plt.xlabel("Возраст")
plt.ylabel("Количество")

plt.show()

# scatterplot

plt.figure()

sns.scatterplot(data=df, x="Age", y="Fare", hue="Sex")

plt.title("Связь возраста и стоимости билета")
plt.xlabel("Возраст")
plt.ylabel("Стоимость билета")

plt.show()

# boxplot

plt.figure()

sns.boxplot(data=df, x="Pclass", y="Fare")

plt.title("Стоимость билета по классам")
plt.xlabel("Класс")
plt.ylabel("Стоимость билета")

plt.show()

# heatmap корреляций

plt.figure()

# числовые столбцы
corr = df[["Age", "Fare", "SibSp", "Parch"]].corr()

sns.heatmap(corr, annot=True, cmap="coolwarm")

plt.title("Матрица корреляций")

plt.show()

                     # ГРАФИКИ PLOTLY

# scatterplot

fig = px.scatter(df, x="Age", y="Fare", color="Sex", title="Возраст и стоимость билета")

fig.show()

# line plot

line_data = df.groupby("Pclass")["Fare"].mean().reset_index()

fig = px.line(line_data, x="Pclass", y="Fare", title="Средняя стоимость билета по классам")

fig.show()

# bar chart

bar_data = df["Survived"].value_counts().reset_index()

bar_data.columns = ["Survived", "Count"]

fig = px.bar(bar_data, x="Survived", y="Count", title="Количество выживших пассажиров")

fig.show()

# heatmap

fig = px.imshow(corr, text_auto=True, title="Heatmap корреляций")

fig.show()

# dropdown

fig = px.scatter(df, x="Age", y="Fare", color="Pclass", title="Интерактивный график")

# меню
fig.update_layout(
    updatemenus=[
        {
            "buttons": [
                {
                    "label": "Возраст и стоимость билета",
                    "method": "update",
                    "args": [
                        {
                            "x": [df["Age"]],
                            "y": [df["Fare"]]
                        },
                        {
                            "title": "Возраст и стоимость билета"
                        }
                    ]
                },
                {
                    "label": "Возраст и количество родственников",
                    "method": "update",
                    "args": [
                        {
                            "x": [df["Age"]],
                            "y": [df["SibSp"]]
                        },
                        {
                            "title": "Возраст и количество родственников"
                        }
                    ]
                }

            ]
        }
    ]
)

fig.show()