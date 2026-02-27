import numpy as np
from tensorflow.keras.layers import Input, Conv1D, GRU, TimeDistributed, RepeatVector, BatchNormalization, ReLU, Add, Bidirectional, LSTM, MultiHeadAttention, LayerNormalization, Dense, Dropout, Flatten
from tensorflow.keras.models import Model
from tensorflow.keras.utils import to_categorical
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import load_model


def residual_conv_block(x, filters, kernel_size):
    shortcut = x
    x = Conv1D(filters, kernel_size, padding='same', activation=None)(x)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    x = Conv1D(filters, kernel_size, padding='same', activation=None)(x)
    x = BatchNormalization()(x)
    x = Add()([x, shortcut])
    x = ReLU()(x)
    return x

def transformer_encoder(x, head_size, num_heads, ff_dim, dropout=0.1):
    x_norm = LayerNormalization()(x)
    attn_output = MultiHeadAttention(num_heads=num_heads, key_dim=head_size, dropout=dropout)(x_norm, x_norm)
    x = Add()([x, attn_output])
    x_norm = LayerNormalization()(x)
    ff_output = Dense(ff_dim, activation='relu')(x_norm)
    ff_output = Dropout(dropout)(ff_output)
    ff_output = Dense(x.shape[-1])(ff_output)
    x = Add()([x, ff_output])
    return x

def build_Hyb_DCBi_Tr(input_shape):
    inputs = Input(shape=input_shape)

    x = Conv1D(64, 3, padding='same')(inputs)
    x = BatchNormalization()(x)
    x = ReLU()(x)
    
    x = residual_conv_block(x, 64, 3)
    x = residual_conv_block(x, 64, 3)

    x = Bidirectional(LSTM(128, return_sequences=True))(x)

    x = transformer_encoder(x, head_size=64, num_heads=4, ff_dim=128, dropout=0.2)

    x = Flatten()(x)
    x = Dense(128, activation='relu')(x)
    x = Dropout(0.2)(x)

    model = Model(inputs, x)
    return model


def train_Hyb_DCBi_Tr(X_train, y_train, X_test, y_test, input_shape, num_classes):
    model_base = build_Hyb_DCBi_Tr(input_shape)

    output = Dense(num_classes, activation='softmax', name='classifier')(model_base.output)
    model = Model(model_base.input, output)

    model.compile(optimizer=Adam(learning_rate=0.001),
                  loss='categorical_crossentropy',
                  metrics=['accuracy'])

    y_train = to_categorical(y_train, num_classes)
    y_test = to_categorical(y_test, num_classes)

    model.fit(X_train, y_train,
                        validation_data=(X_test, y_test),
                        epochs=300,
                        batch_size=32,
                        verbose=0)
    return  model


# Auto Encoder Gated Recurrent Unit (AE GRU)

def build_ae_gru(input_shape):
    inputs = Input(shape=input_shape)

    # Encoder
    encoded = GRU(128, activation='relu', return_sequences=True, dropout=0.2)(inputs)
    encoded = GRU(64, activation='relu', return_sequences=False, dropout=0.2)(encoded)

    # Latent space
    latent = Dense(32, activation='relu')(encoded)

    # Decoder
    decoded = RepeatVector(input_shape[0])(latent)
    decoded = GRU(64, activation='relu', return_sequences=True, dropout=0.2)(decoded)
    decoded = GRU(128, activation='relu', return_sequences=True, dropout=0.2)(decoded)
    decoded = TimeDistributed(Dense(input_shape[-1]), name="reconstruction")(decoded)

    features = Dense(128, activation='relu')(latent)

    model = Model(inputs, [decoded, features])
    return model


def train_AE_GRU(X_train, y_train, X_test, y_test, input_shape, num_classes):

    base_model = build_ae_gru(input_shape)
    classifier_output = Dense(num_classes, activation='softmax', name='classifier')(base_model.output[1])
    
    model = Model(inputs=base_model.input, outputs=classifier_output)
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    y_train = to_categorical(y_train, num_classes)
    y_test = to_categorical(y_test, num_classes)
    
    model.fit(
        X_train,
        y_train,
        validation_data=(X_test, y_test),
        epochs=300,
        batch_size=32,
        verbose=0
    )
    
    return model


def test_model1(X_test, Model_path, axis):
    model = load_model(Model_path)
    
    # Get predicted class probabilities
    pred_probs = model.predict(X_test)
    
    pred_labels = np.argmax(pred_probs, axis=1)

    return pred_labels


def test_model2(X_test, Model_path, axis):
    model = load_model(Model_path)
    
    # Get predicted class probabilities
    pred_probs = model.predict(X_test)
    
    # Get predicted class labels
    pred_labels = np.argmax(pred_probs, axis=1)
    return pred_labels


