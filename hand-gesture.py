#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2 as cv
import mediapipe as mp
import numpy as np
import pyautogui

# Nome e versão do programa
#==========================
nome_prog = "hand-gesture"
ver = "1.0"

mp_drawing = mp.solutions.drawing_utils
mp_hands = mp.solutions.hands

# Controle da câmera
#===================
class Camera:

    def __init__(self):
        self.camera = cv.VideoCapture(1)

    def capturar_imagem(self):
        status, frame = self.camera.read()
        return status, frame

    def exibir_imagem(self, image):
        cv.imshow("Camera", image)

# Reconhecimento dos gestos das mãos
#===================================
class ReconhecimentoMaos:

    def __init__(self):
        self.digitando_l = False
        self.digitando_o = False
        self.digitando_a = False

        self.ultimo_estado_dedo_l = False
        self.ultimo_estado_dedo_o = False
        self.ultimo_estado_dedo_a = False

    # Processa a imagem e reconhece os gestos
    #========================================
    def reconhecer(self, frame, hands):

        # BGR 2 RGB
        #==========
        image = cv.cvtColor(frame, cv.COLOR_BGR2RGB)

        # Flip on horizontal
        #===================
        image = cv.flip(image, 1)

        # Set flag
        #=========
        image.flags.writeable = False

        # Detections
        #===========
        results = hands.process(image)

        # Set flag to true
        #=================
        image.flags.writeable = True

        # RGB 2 BGR
        #==========
        image = cv.cvtColor(image, cv.COLOR_RGB2BGR)

        # Detections
        #===========
        print(results)

        # Rendering results
        #==================
        if results.multi_hand_landmarks:
            for num, hand in enumerate(results.multi_hand_landmarks):

                mp_drawing.draw_landmarks(
                    image, hand, mp_hands.HAND_CONNECTIONS
                )

                dedo_medio_abaixado_l = (
                    hand.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y >
                    hand.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_MCP].y
                )

                if dedo_medio_abaixado_l and not self.ultimo_estado_dedo_l:
                    # Inicie ou continue a digitar 'L'
                    #================================
                    self.digitando_l = True
                    pyautogui.press('l')

                    # Desenhe 'L' na imagem
                    #======================
                    x = int(hand.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].x * image.shape[1])
                    y = int(hand.landmark[mp_hands.HandLandmark.MIDDLE_FINGER_TIP].y * image.shape[0])

                    cv.putText(image, 'L', (x, y), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv.LINE_AA)

                elif not dedo_medio_abaixado_l and self.ultimo_estado_dedo_l:
                    # Pare de digitar 'L'
                    #====================
                    self.digitando_l = False

                self.ultimo_estado_dedo_l = dedo_medio_abaixado_l

                dedo_indicador_abaixado_o = (
                    hand.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y >
                    hand.landmark[mp_hands.HandLandmark.INDEX_FINGER_MCP].y
                )

                if dedo_indicador_abaixado_o and not self.ultimo_estado_dedo_o:
                    # Inicie ou continue a digitar 'O'
                    #================================
                    self.digitando_o = True
                    pyautogui.press('o')

                    # Desenhe 'O' na imagem
                    #======================
                    x = int(hand.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].x * image.shape[1])
                    y = int(hand.landmark[mp_hands.HandLandmark.INDEX_FINGER_TIP].y * image.shape[0])

                    cv.putText(image, 'O', (x, y), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv.LINE_AA)

                elif not dedo_indicador_abaixado_o and self.ultimo_estado_dedo_o:
                    # Pare de digitar 'O'
                    #======================
                    self.digitando_o = False

                self.ultimo_estado_dedo_o = dedo_indicador_abaixado_o

                dedo_anelar_abaixado_a = (
                    hand.landmark[mp_hands.HandLandmark.RING_FINGER_TIP].y >
                    hand.landmark[mp_hands.HandLandmark.RING_FINGER_MCP].y
                )

                if dedo_anelar_abaixado_a and not self.ultimo_estado_dedo_a:
                    # Inicie ou continue a digitar 'A'
                    #=================================
                    self.digitando_a = True
                    pyautogui.press('a')

                    # Desenhe 'A' na imagem
                    #======================
                    x = int(hand.landmark[mp_hands.HandLandmark.RING_FINGER_TIP].x * image.shape[1])
                    y = int(hand.landmark[mp_hands.HandLandmark.RING_FINGER_TIP].y * image.shape[0])

                    cv.putText(image, 'A', (x, y), cv.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2, cv.LINE_AA)

                elif not dedo_anelar_abaixado_a and self.ultimo_estado_dedo_a:
                    # Pare de digitar 'A'
                    #====================
                    self.digitando_a = False

                self.ultimo_estado_dedo_a = dedo_anelar_abaixado_a

        return image

# Controle e execução do sistema
#================================
class Sistema:

    def __init__(self):
        self.camera = Camera()
        self.reconhecimento = ReconhecimentoMaos()
        self.rodando = True

    # Executa o reconhecimento em tempo real
    #=======================================
    def executar(self):

        with mp_hands.Hands(
            min_detection_confidence=0.8,
            min_tracking_confidence=0.5
        ) as hands:

            while self.rodando:

                status, frame = self.camera.capturar_imagem()

                image = self.reconhecimento.reconhecer(frame, hands)

                if not status or cv.waitKey(1) & 0xff == ord('q'):
                    self.rodando = False

                self.camera.exibir_imagem(image)

        cv.destroyAllWindows()

# Inicialização e Encerramento do Programa
# ========================================
if __name__ == "__main__":
    sistema = Sistema()
    try:
        sistema.executar()
        
    except KeyboardInterrupt:
        print(f"\nObrigado por usar o {nome_prog} v{ver}!")


