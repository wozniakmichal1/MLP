import os
import MLP
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt

def get_valid_input(prompt, expected_type=int):
    while True:
        user_input = input(prompt)
        try:
            if expected_type == int:
                return int(user_input)
            elif expected_type == float:
                return float(user_input)
            return user_input
        except ValueError:
            print(f"Błędny format. Oczekiwano: {expected_type.__name__}. Spróbuj ponownie.")

def load_file(network):
    print("Nazwy plików: ")
    files = os.listdir('network_saved')
    number = 1
    for file in files:
        print(f"{number}. {file}")
        number += 1
    file_name = get_valid_input("Podaj numer pliku z listy do wczytania: ", int)
    network.load_network(files[file_name-1])

def drawErrorFig(file_name):
    epochs = []
    errors = []
    with open(f'network_stats/MLP_training_{file_name}', 'r') as file:
        for line in file:
            epoch, error = line.strip().split(',')
            epochs.append(float(epoch))
            errors.append(float(error))

    plt.plot(epochs, errors)
    plt.xlabel("Epoka")
    plt.ylabel("Błąd")
    plt.title("Krzywa błędu")
    plt.grid(True)
    plt.ylim(0.0, max(errors) + 0.01)

    plt.show()

if __name__ == '__main__':
    os.system('clear')
    data = pd.read_csv('iris.data',delimiter=',',header=None,names=['sepal_length','sepal_width','petal_length','petal_width','class'])
    if data.isnull().values.any():
        print("Nie udało się wczytać pliku")
        exit()
    class_mapping = {
        'Iris-setosa': [1, 0, 0],
        'Iris-versicolor': [0, 1, 0],
        'Iris-virginica': [0, 0, 1]
    }
    data['class'] = data['class'].map(class_mapping)
    X_full_test = data.drop('class',axis=1).values
    Y_full_test = data["class"].tolist()
    X_train, X_test, y_train, y_test = train_test_split(data.drop('class', axis=1), data['class'], test_size=0.95, random_state=42)
    input_train = X_train.values
    output_train = y_train.tolist()
    input_test = X_test.values
    output_test = y_test.tolist()

    while True:
        print("Wybierz typ zadania:")
        print("1. Klasyfikacja")
        print("2. Autoenkoder")
        print("3. Wyjscie")
        taks_type = get_valid_input("Wybór: ")
        if taks_type == 1:
            print("Wybierz sieć:")
            print("1. Losowe wagi")
            print("2. Wczytanie z pliku")
            network_type = get_valid_input("Wybór: ")
            if network_type == 1:
                input_features = 4
                number_of_layers = get_valid_input("Podaj ilość warstw ukrytych: ")
                layers = []
                for i in range(number_of_layers):
                    n_neurons = get_valid_input(f"Podaj ilość neuronów w {i + 1} warstwie: ")
                    layers.append(n_neurons)
                layers.append(3)
                network = MLP.MLP(layers, input_features)
            elif network_type == 2:
                network = MLP.MLP([], 0)
                load_file(network)
            else:
                print("Nieprawidłowy wybór")
                exit()
            loop = True
            while loop:
                print("Wybierz typ działania:")
                print("1. Trening")
                print("2. Testowanie")
                print("3. Zapis wagi do pliku")
                print("4. Wczytanie wag z pliku")
                print(f"5. Włącz/wyłącz bias (aktualny stan: {network.get_curr_bias_state()})")
                print("6. Wyjście")
                action = get_valid_input("Wybór: ")
                if action == 1:
                    learning_rate = get_valid_input("Podaj szybkość uczenia: ", float)
                    momentum = get_valid_input("Podaj moment: ", float)
                    print("Podaj warunek zakończenia nauki:\n1. Ilość epok\n2. Błąd")
                    condition = get_valid_input("Wybór(1/2): ", int)
                    if condition == 1:
                        epochs = get_valid_input("Podaj ilość epok: ", int)
                        error = 0.0
                    elif condition == 2:
                        error = get_valid_input("Podaj błąd: ", float)
                        epochs = 100000

                    file_name = input(
                        "Podaj nazwę pliku do jakiego zostaną zapisane informacje o błędzie w każdej epoce: ")

                    print("Czy wzorce treningowe mają być zmienne dla każdej epoki?\n1. Tak\n2. Nie")
                    randomized_input = get_valid_input("Wybór(1/2): ", int)
                    if randomized_input == 1:
                        network.train_network(learn_input=input_train,
                                              learn_output=output_train,
                                              test_input=input_test,
                                              test_output=output_test,
                                              randomized_input=True,
                                              learning_rate=learning_rate,
                                              momentum=momentum,
                                              epochs=epochs,
                                              error=error,
                                              file_name=file_name)
                        drawErrorFig(file_name)

                    elif randomized_input == 2:
                        network.train_network(learn_input=input_train,
                                              learn_output=output_train,
                                              test_input=input_test,
                                              test_output=output_test,
                                              randomized_input=False,
                                              learning_rate=learning_rate,
                                              momentum=momentum,
                                              epochs=epochs,
                                              error=error,
                                              file_name=file_name)
                        drawErrorFig(file_name)

                    else:
                        print("Nieprawidłowy wybór. Trening nie będzie przeprowadzony.")
                elif action == 2:
                    file_name = input(
                        "Podaj nazwę pliku do jakiego zostaną zapisane informacje o sieci i klasyfikacji: ")
                    class_names = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']

                    error, total_acc, per_class_acc, y_true, cm, raport, pattern_details = (
                        network.test_network(X_full_test, Y_full_test, class_names))
                    if not os.path.exists('network_stats'):
                        os.makedirs('network_stats')
                    with open(f'network_stats/MLP_IrisClassification_{file_name}', 'w', encoding='utf-8') as file:
                        file.write("==== Statystyki klasyfikacji ====\n\n")

                        file.write(f"Całkowity błąd: {error}\n")
                        file.write(f"Łączna liczba poprawnie sklasyfikowanych: {total_acc}/{len(y_true)}\n\n")

                        file.write("Klasyfikacja rozbita na klasy:\n")
                        for i, class_name in enumerate(class_names):
                            file.write(f"{class_name}: {per_class_acc[i]}/{np.sum(y_true == i)}\n")

                        file.write("\nMacierz pomyłek:\n")
                        cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
                        file.write(cm_df.to_string())

                        file.write("\n\nPrecison, recall i Fmeasure:\n")
                        file.write(f"{'':>15} {'Precision':>10} {'Recall':>10} {'Fmeasure':>10}\n")
                        for class_name in class_names:
                            class_data = raport[class_name]
                            file.write(
                                f"{class_name:>15} {class_data['precision']:10.2f} {class_data['recall']:10.2f} {class_data['f1-score']:10.2f}\n")

                        file.write("\n\n==== Informacje o poszczególnych wzorcach ====\n\n")
                        for i in range(len(pattern_details)):
                            file.write(f"===Wzorzec wejściowy {i + 1}: {pattern_details[i]['input']}===\n")
                            file.write(f"Pożądany wzorzec odpowiedzi: {pattern_details[i]['expected']}\n")
                            file.write(f"Błąd dla całego wzorca: {pattern_details[i]['error']}\n\n")
                            file.write(
                                f"Błędy na kolejnych wyjściach sieci: {pattern_details[i]['errors_per_output']}\n\n")
                            file.write(f"Wartości neuronów wyjściowych: {pattern_details[i]['layer_outputs']}\n\n")
                            file.write(f"Wagi neurnów: {pattern_details[i]['layer_weights']}\n\n")
                    print("Informacje zostały zapisane!")

                elif action == 3:
                    file_name = input("Podaj nazwę pliku do zapisu: ")
                    network.save_network(file_name)
                elif action == 4:
                    load_file(network)
                elif action == 5:
                    network.change_bias_state()
                elif action == 6:
                    loop = False
                else:
                    print("Nieprawidłowy wybór")
        elif taks_type == 2:
            autoencoder_input_output = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]

            print("Wybierz sieć:")
            print("1. Losowe wagi")
            print("2. Wczytanie z pliku")
            network_type = get_valid_input("Wybór: ")
            if network_type == 1:
                network = MLP.MLP([2, 4], 4)
            elif network_type == 2:
                network = MLP.MLP([2, 4], 4)
                load_file(network)
            else:
                print("Nieprawidłowy wybór")
                exit()

            loop = True
            while loop:
                print("Wybierz typ działania:")
                print("1. Trening")
                print("2. Testowanie")
                print("3. Zapis wagi do pliku")
                print("4. Wczytanie wag z pliku")
                print(f"5. Włącz/wyłącz bias (aktualny stan: {network.get_curr_bias_state()})")
                print("6. Wyjście")
                action = get_valid_input("Wybór: ")

                if action == 1:
                    learning_rate = get_valid_input("Podaj szybkość uczenia: ", float)
                    momentum = get_valid_input("Podaj moment: ", float)
                    print("Podaj warunek zakończenia nauki:\n1. Ilość epok\n2. Błąd")
                    condition = get_valid_input("Wybór(1/2): ", int)
                    if condition == 1:
                        epochs = get_valid_input("Podaj ilość epok: ", int)
                        error = 0.0
                    elif condition == 2:
                        error = get_valid_input("Podaj błąd: ", float)
                        epochs = 1000000

                    file_name = input(
                        "Podaj nazwę pliku do jakiego zostaną zapisane informacje o błędzie w każdej epoce: ")

                    network.train_network(
                        learn_input=autoencoder_input_output,
                        learn_output=autoencoder_input_output,
                        test_input=autoencoder_input_output,
                        test_output=autoencoder_input_output,
                        randomized_input=True,
                        learning_rate=learning_rate,
                        momentum=momentum,
                        epochs=epochs,
                        error=error,
                        file_name=file_name
                    )
                    drawErrorFig(file_name)

                elif action == 2:
                    file_name = input(
                        "Podaj nazwę pliku do jakiego zostaną zapisane informacje o sieci i autoenkoderze: ")

                    hidden, total_error, pattern_details = network.test_network_autoencoder(
                        autoencoder_input_output)

                    if not os.path.exists('network_stats'):
                        os.makedirs('network_stats')

                    with open(f'network_stats/MLP_autoencoderClassification_{file_name}', 'w',
                              encoding='utf-8') as file:
                        file.write("===Informacje o enkoderze===\n\n")
                        file.write(f"Całkowity błąd: {total_error}\n")
                        bias = "On" if network.get_curr_bias_state() else "Off"
                        file.write(f"Bias: {bias}\n\n")

                        file.write(f"Wartości neuronów ukrytych (warstwa 2):\n")
                        for i, neuron in enumerate(hidden):
                            file.write(f"{neuron}")
                            file.write(f" - wzorzec wejściowy {i + 1}: {pattern_details[i]['input']}\n")

                        file.write("\n==== Informacje o poszczególnych wzorcach ====\n\n")
                        for i in range(len(pattern_details)):
                            file.write(f"===Wzorzec wejściowy {i + 1}: {pattern_details[i]['input']}===\n")
                            file.write(f"Pożądany wzorzec odpowiedzi: {pattern_details[i]['expected']}\n")
                            file.write(f"Błąd dla całego wzorca: {pattern_details[i]['error']}\n\n")
                            file.write(
                                f"Błędy na kolejnych wyjściach sieci: {pattern_details[i]['errors_per_output']}\n\n")
                            file.write(f"Wartości neuronów wyjściowych: {pattern_details[i]['layer_outputs']}\n\n")
                            file.write(f"Wagi neurnów: {pattern_details[i]['layer_weights']}\n\n")
                    print("Informacje zostały zapisane!")


                elif action == 3:
                    file_name = input("Podaj nazwę pliku do zapisu: ")
                    network.save_network(file_name)

                elif action == 4:
                    load_file(network)

                elif action == 5:
                    network.change_bias_state()

                elif action == 6:
                    loop = False

                else:
                    print("Nieprawidłowy wybór")

        elif taks_type == 3:
            print("Zamykanie...")
            exit()
        else:
            print("Nieprawidłowy wybór")
