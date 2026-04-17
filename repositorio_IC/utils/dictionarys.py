#
#  TRABALHO FEITO POR: GUSTAVO ROCHA DE BARROS
# COM SUPORTE DO ORIENTADOR JOÃO BAPTISTA E LABORATÓRIO SMT - UFRJ
# DIREITOS AUTORAIS
#

"""Subpacote - repositorio_IC/utils/dictionarys - Cria as estruturas dos dicionários de treino, teste e validação"""

from ..network.train import*
from ..network.test import*
from ..network.validation import*


def interactive_train(model, dictionary, num_epochs, epoch,  interactive_train, loss_fn, optimizer, train_dataloader):

    # Training
    train_loss, train_accuracy = train_model(model, optimizer, loss_fn, train_dataloader.train)
    dictionary[interactive_train][0]['train']['loss'].append(train_loss)
    dictionary[interactive_train][0]['train']['accuracy'].append(train_accuracy)

    print(f'Train Continuous Epoch [{epoch + 1}/{num_epochs}], Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2f}%\n')


    return dictionary


def interactive_validation_test(model, dictionary, interactive_train, interactive_epsilon, num_epochs, epoch, loss_fn, eval_dataloader):

    # Validação
    val_loss, val_accuracy = validate_model(model, loss_fn, eval_dataloader.validation)
    dictionary[interactive_train][interactive_epsilon]['val']['loss'].append(val_loss)
    dictionary[interactive_train][interactive_epsilon]['val']['accuracy'].append(val_accuracy)

    # Teste
    test_loss, test_accuracy = test_model(model, eval_dataloader.test)
    dictionary[interactive_train][interactive_epsilon]['test']['loss'].append(test_loss)
    dictionary[interactive_train][interactive_epsilon]['test']['accuracy'].append(test_accuracy)

    print(f'Validation Continuous Epoch [{epoch + 1}/{num_epochs}], Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.2f}%')
    print(f'Test Continuous Epoch [{epoch + 1}/{num_epochs}], Loss: {test_loss:.4f}, Accuracy: {test_accuracy:.2f}%')

    # >>> A ÚNICA MUDANÇA É AQUI <<<
    # Retorna um dicionário simples com os resultados da validação para o early stopping.
    return {'loss': val_loss, 'accuracy': val_accuracy}

#--------------------------------------------------------------------------------------------------------------------------------------------------------------------------

def distilled_train(model, dictionary, num_epochs, epoch, temp_train_key, temp_train, ratio_key, loss_fn, optimizer, train_dataloader):

    # Training
    train_loss, train_accuracy = train_model(model, optimizer, loss_fn, train_dataloader.train, temp_train)
    dictionary[temp_train_key][ratio_key][0]['train']['loss'].append(train_loss)
    dictionary[temp_train_key][ratio_key][0]['train']['accuracy'].append(train_accuracy)

    print(f'Train Temperature: [{temp_train}] Epoch [{epoch + 1}/{num_epochs}], Loss: {train_loss:.4f}, Accuracy: {train_accuracy:.2f}%\n')


    return dictionary



def distilled_validation_test(model, dictionary, temp_train, ratio_key, temp_val, epsilon, num_epochs, epoch, loss_fn, eval_dataloader):

    # Validação (cálculo principal para o early stopping)
    val_loss, val_accuracy = validate_model(model, loss_fn, eval_dataloader.validation, temp_val)
    dictionary[temp_train][ratio_key][epsilon]['val']['loss'].append(val_loss)
    dictionary[temp_train][ratio_key][epsilon]['val']['accuracy'].append(val_accuracy)

    # Teste
    test_loss, test_accuracy = test_model(model, eval_dataloader.test, temp_val)
    dictionary[temp_train][ratio_key][epsilon]['test']['loss'].append(test_loss)
    dictionary[temp_train][ratio_key][epsilon]['test']['accuracy'].append(test_accuracy)

    print(f'Validation Temperature: [{temp_val}] Epoch [{epoch + 1}/{num_epochs}], Loss: {val_loss:.4f}, Accuracy: {val_accuracy:.2f}%')
    print(f'Test Temperature: [{temp_val}] Epoch [{epoch + 1}/{num_epochs}], Loss: {test_loss:.4f}, Accuracy: {test_accuracy:.2f}%')

    return dictionary