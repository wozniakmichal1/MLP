import numpy as np
import os
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score

class MLP:
    def __init__(self,number_of_neurons_in_layers,number_of_input_features,bias=True):
        self._layer_input = []
        self._layer_output_pre_activation = []
        self._layer_output_post_activation = []
        self._layers = []
        self._bias = bias
        self._last_network_output = []
        self._prev_updates = []
        self._initialize_network_layers(number_of_neurons_in_layers, len(number_of_neurons_in_layers), number_of_input_features)
        
    def _initialize_network_layers(self, neurons_per_layer, total_layers, input_size):
        weights_per_layer = self._calculate_weights_per_layer(neurons_per_layer, total_layers, input_size)
        for i in range(total_layers):
            layer = 2 * np.random.rand(neurons_per_layer[i], weights_per_layer[i]) - 1
            self._layers.append(layer)
            self._prev_updates.append(np.zeros_like(layer))

    def _calculate_weights_per_layer(self, neurons_per_layer, total_layers, input_size):
        weights_counts = []
        weights_counts.append(input_size + 1)
        for i in range(1, total_layers):
            prev_layer_neurons_with_bias = neurons_per_layer[i-1] + 1
            weights_counts.append(prev_layer_neurons_with_bias)
        return weights_counts

    def get_curr_bias_state(self):
        return self._bias

    def change_bias_state(self):
        self._bias = not self._bias
        
    def _activation(self,x):
        return 1/(1+np.exp(-x))
    
    def _activation_derivative(self,x):
        return self._activation(x)*(1-self._activation(x))
    
    def _forward_propagation(self, input):
        self._layer_input = []
        self._layer_output_pre_activation = []
        self._layer_output_post_activation = []
        current_input = np.array(input)
        for layer in self._layers:
            input_with_bias = np.insert(current_input, 0, 1.0 if self._bias else 0.0)
            self._layer_input.append(input_with_bias)
            mul_input_with_weights = np.dot(layer, input_with_bias)
            self._layer_output_pre_activation.append(mul_input_with_weights)
            current_input = self._activation(mul_input_with_weights)
            self._layer_output_post_activation.append(current_input)
        return current_input
                
    def _back_propagation(self,correct_output,learning_rate=1,momentum=0.0):
        __correct_output = correct_output
        deltas = [[] for i in range(len(self._layers))]
        for layer in range(len(self._layers)-1,-1,-1):
            delta_layer = []
            is_last_layer = layer == len(self._layers)-1
            for neuron in range(len(self._layers[layer])):
                output_diff_correct = self._layer_output_post_activation[layer][neuron] - __correct_output[neuron] \
                    if is_last_layer else sum(deltas[layer+1][n] * self._layers[layer+1][n][neuron+1]
                                              for n in range(len(deltas[layer+1])))
                df = self._activation_derivative(self._layer_output_pre_activation[layer][neuron])
                delta = output_diff_correct*df
                delta_layer.append(delta)
                gradients = delta * self._layer_input[layer]
                update = learning_rate * gradients + momentum * self._prev_updates[layer][neuron]
                self._prev_updates[layer][neuron] = update
            deltas[layer] = delta_layer
        for i in range(len(self._layers)):
            self._layers[i] = np.subtract(self._layers[i],self._prev_updates[i])
        
    def save_network(self, file_name):
        if not os.path.exists('network_saved'):
            os.makedirs('network_saved')
        np.savez(f'network_saved/{file_name}', *self._layers)

    def load_network(self, file_name):
        data = np.load(f'network_saved/{file_name}')
        self._layers = [None] * len(data)
        for i in range(len(self._layers)):
            self._layers[i] = data[f"arr_{i}"]


    def test_network(self, input_data, expected_data, class_names):
        total_error = 0.0
        y_pred = []
        y_true = []
        pattern_details = []

        for i in range(len(input_data)):
            result = self._forward_propagation(input_data[i])
            errors_per_output = [(1 / 2) * (result[j] - expected_data[i][j]) ** 2 for j in range(len(result))]
            pattern_error = sum(errors_per_output)
            total_error += pattern_error
            y_pred.append(np.argmax(result))
            y_true.append(np.argmax(expected_data[i]))

            pattern_details.append({
                'input': input_data[i],
                'expected': expected_data[i],
                'error': pattern_error,
                'errors_per_output': errors_per_output,
                'layer_outputs': self._layer_output_post_activation[-1].tolist(),
                'layer_weights': [layer.tolist() for layer in self._layers]
            })

        y_pred = np.array(y_pred)
        y_true = np.array(y_true)

        cm = confusion_matrix(y_true, y_pred)
        raport = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
        total_acc = accuracy_score(y_true, y_pred, normalize=False)
        per_class_acc = np.diag(cm)

        total_error /= len(input_data)
        total_error /= len(expected_data[0])

        return total_error, total_acc, per_class_acc, y_true, cm, raport, pattern_details

    def test_network_autoencoder(self, input_output_data):
        total_error = 0.0
        hidden = []
        pattern_details = []
        for i in range(len(input_output_data)):
            result = self._forward_propagation(input_output_data[i])
            errors_per_output = [(1 / 2) * (result[j] - input_output_data[i][j]) ** 2 for j in range(len(result))]
            pattern_error = sum(errors_per_output)
            total_error += pattern_error


            hidden.append(self._layer_output_post_activation[0])
            pattern_details.append({
                'input': input_output_data[i],
                'expected': input_output_data[i],
                'error': pattern_error,
                'errors_per_output': errors_per_output,
                'layer_outputs': self._layer_output_post_activation[-1].tolist(),
                'layer_weights': [layer.tolist() for layer in self._layers]
            })

        total_error /= len(input_output_data)
        total_error /= len(input_output_data[0])

        return hidden, total_error, pattern_details

    def _calculate_error(self, output, expected_output):
        error = 0.0
        for i in range(len(output)):
            error += (1/2)*(output[i] - expected_output[i])**2
        return error
    
    def train_network(self,learn_input, learn_output, test_input, test_output,
                      randomized_input, learning_rate, momentum, epochs, error,
                      file_name):
        _learn_input = np.array(learn_input)
        _test_input = np.array(test_input)
        _learn_output = np.array(learn_output)
        _test_output = np.array(test_output)

        if not os.path.exists('network_stats'):
            os.makedirs('network_stats')
        with open(f'network_stats/MLP_training_{file_name}', 'w') as file:
            for i in range(epochs):
                __error = 0.0
                if randomized_input:
                    random_indices = np.random.permutation(len(_learn_input))
                    _learn_input = _learn_input[random_indices]
                    _learn_output = _learn_output[random_indices]
                for j in range(len(_learn_input)):
                    self._forward_propagation(_learn_input[j])
                    self._back_propagation(_learn_output[j], learning_rate, momentum)
                for k in range(len(_test_input)):
                    result = self._forward_propagation(_test_input[k])
                    __error += self._calculate_error(result, _test_output[k])

                __error /= len(_test_input)
                __error /= len(_test_output[0])

                file.write(f"{i+1},{__error}\n")
                if __error <= error:
                    break