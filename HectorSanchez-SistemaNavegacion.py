import pyzed.sl as sl
import cv2
import numpy as np
import time
import json
import roslibpy

# --- FUNCION DE RADAR GEOMETRICO ---
def calcular_obstaculo_zona(sub_matriz_profundidad):
    
    # tomamos una muestra reducida de pixeles - 1 de cada 4 - para ahorrar CPU
    submuestreo = sub_matriz_profundidad[::4, ::4]
    
    # filtramos los datos validos: descartamos errores (infinitos) y objetos que a menos de 20 cm (zona ciega)
    mascara = np.isfinite(submuestreo) & (submuestreo > 0.2)
    
    # Si hay distancias reales en esa zona - aplicar filtro estadistico
    if np.any(mascara):
        # V2 - percentil - Usamos el percentil 5 para obtener la distancia
        valor_umbral = np.percentile(submuestreo[mascara], 5)
        indices = np.where((submuestreo <= valor_umbral) & mascara) # coordenadas del punto que cumple la condicion

        # V1 - valor minimo - mas precisa pero susceptible a errores de falsas detecciones
        #   valor_min = np.min(submuestreo[mascara])
        #   indices = np.where((submuestreo == valor_min) & mascara)
        
        # multiplicamos por 4 para volver a la escala original de la imagen
        y_rel = indices[0][0] * 4
        x_rel = indices[1][0] * 4
        return float(valor_umbral), (int(x_rel), int(y_rel))
        # V1 - return valor_min, (x_rel, y_rel)
        
    # si la zona esta despejada devolvemos "infinito"
    return float('inf'), (None, None)

# --- LOGICA DE INTERFAZ ---
def obtener_color_alerta(distancia):
    if distancia < 0.3:
        return (0, 0, 255), 2      # ROJO: peligro critico (<30 cm)
    elif distancia < 1.5:
        return (0, 255, 255), 2    # AMARILLO: advertencia (entre 0.3m y 1.5m)
    elif distancia == float('inf'):
        return (80, 80, 80), 1     # GRIS: zona libre de obstaculos
    else:
        return (0, 255, 0), 1      # VERDE: zona segura (>1.5m)

def get_estado(distancia):
    if distancia < 0.3: return "rojo"
    if distancia < 1.5: return "amarillo"
    if distancia == float('inf'): return "gris"
    return "verde"

def main():
    # --- [ROS] INICIALIZACION ---
    ros_enabled = False
    ultimo_error = ""
    try:
        ros_client = roslibpy.Ros(host='localhost', port=9090)
        ros_client.run(timeout=3)
        if ros_client.is_connected:
            talker = roslibpy.Topic(ros_client, '/zed_perception/data', 'std_msgs/String')
            ros_enabled = True
            print("[ROS] CONEXION EXITOSA")
    except: 
        print("[ROS] CONEXION FALLIDA")
        pass

    # --- 1. CONFIGURACION E INICIALIZACION DE LA CAMARA ZED ---
    zed = sl.Camera()
    init_params = sl.InitParameters()
    
    # modo NEURAL genera un mapa 3D ultra preciso pero consume bastantes recursos
    init_params.depth_mode = sl.DEPTH_MODE.NEURAL         # modo mapas de profundidad
    init_params.coordinate_units = sl.UNIT.METER          # unidad de medir - metros
    init_params.camera_resolution = sl.RESOLUTION.HD720   # resolucion camara - 720p

    # iniciamos la camara fisica
    if zed.open(init_params) != sl.ERROR_CODE.SUCCESS:
        print("Error al abrir la cámara ZED")
        return

    # --- 2. RASTREO DE POSICION (TRACKING) ---
    zed.enable_positional_tracking()

    # --- 3. CONFIGURACION DEL MOTOR DE INTELIGENCIA ARTIFICIAL (IA) ---
    obj_param = sl.ObjectDetectionParameters()
    obj_param.enable_tracking = True # recuerda los objetos aunque se muevan
    obj_param.detection_model = sl.OBJECT_DETECTION_MODEL.MULTI_CLASS_BOX_MEDIUM # modelo de deteccion ia

    zed.enable_object_detection(obj_param)

    # --- 4. CONTENEDORES DE DATOS Y PARAMETROS ---
    image = sl.Mat()      # imagen visual
    depth_map = sl.Mat()  # matriz de distancias 3D
    objects = sl.Objects() # lista de objetos detectados por IA
    
    obj_runtime_param = sl.ObjectDetectionRuntimeParameters()
    obj_runtime_param.detection_confidence_threshold = 45  # confianza minima 45%

    prev_time = 0 
    
    # --- 5. BUCLE PRINCIPAL DE PROCESAMIENTO ---
    try:
            prev_time = 0
            while True:
                if zed.grab() == sl.ERROR_CODE.SUCCESS:
                    
                    # calculo de FPS (metrica de rendimiento)
                    curr_time = time.time()
                    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
                    prev_time = curr_time
                    
                    # extrae la imagen y la profundidad
                    zed.retrieve_image(image, sl.VIEW.LEFT)
                    zed.retrieve_measure(depth_map, sl.MEASURE.DEPTH)
                    
                    frame = cv2.cvtColor(image.get_data(), cv2.COLOR_BGRA2BGR)
                    depth_data = depth_map.get_data()
                    h, w = frame.shape[:2]
                    
                    # --- A: EL RADAR GEOMETRICO (6 ZONAS) ---
                    col_w, row_h = w // 3, h // 2
                    zonas = {
                        "Sup.Izq": (0, row_h, 0, col_w), "Sup.Cen": (0, row_h, col_w, 2*col_w), "Sup.Der": (0, row_h, 2*col_w, w),
                        "Inf.Izq": (row_h, h, 0, col_w), "Inf.Cen": (row_h, h, col_w, 2*col_w), "Inf.Der": (row_h, h, 2*col_w, w)
                    }

                    # [ROS] diccionario para el mensaje
                    msg_radar = {}

                    for nombre, (y1, y2, x1, x2) in zonas.items():
                        dist, (x_rel, y_rel) = calcular_obstaculo_zona(depth_data[y1:y2, x1:x2])
                        
                        # construccion mensaje radar
                        msg_radar[nombre] = {
                            "distancia": float(dist),
                            "pos": [int(x1 + x_rel), int(y1 + y_rel)] if x_rel is not None else [0, 0],
                            "estado": get_estado(dist)
                        }

                        color, grosor = obtener_color_alerta(dist)
                        
                        # dibuja el area y el punto de impacto
                        cv2.rectangle(frame, (x1, y1), (x2, y2), color, grosor)
                        if x_rel is not None:
                            punto_global = (x1 + x_rel, y1 + y_rel)
                            cv2.circle(frame, punto_global, 6, (0, 0, 255), -1)   # rojo 
                            cv2.circle(frame, punto_global, 8, (255, 255, 255), 1) # borde blanco
                        
                        texto_dist = f"{dist:.2f}m" if dist != float('inf') else "Libre"
                        cv2.putText(frame, f"{nombre}: {texto_dist}", (x1 + 5, y1 + 20), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

                    # --- B: EL ANALIZADOR SEMANTICO (IA) ---
                    zed.retrieve_objects(objects, obj_runtime_param)
                    # [ROS] lista para las detecciones
                    msg_ia = []

                    if objects.is_new:
                        for obj in objects.object_list:
                            tl = (int(obj.bounding_box_2d[0][0]), int(obj.bounding_box_2d[0][1]))
                            br = (int(obj.bounding_box_2d[2][0]), int(obj.bounding_box_2d[2][1]))
                            
                            dist_obj = obj.position[2]
                            
                            # calculo de dimensiones
                            width_px = br[0] - tl[0]
                            height_px = br[1] - tl[1]
                            
                            # construccion mensaje ia
                            msg_ia.append({
                                "tipo": obj.label.name,
                                "distancia": float(dist_obj),
                                "pos": [tl[0], tl[1]],
                                "size_px": [width_px, height_px],
                                "dim_m": [float(obj.dimensions[0]), float(obj.dimensions[1])]
                            })
                            
                            dist_str = f"{dist_obj:.2f}m" if not (np.isnan(dist_obj) or np.isinf(dist_obj)) else "N/A"
                            
                            color_ia = (255, 0, 255) # color magenta bounding box ia
                            cv2.rectangle(frame, tl, br, color_ia, 2)
                            
                            y_pos = tl[1] - 25 if tl[1] - 25 > 15 else tl[1] + 20
                            cv2.putText(frame, f"{obj.label.name} [{dist_str}]", (tl[0], y_pos), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color_ia, 2)
                            cv2.putText(frame, f"W:{obj.dimensions[0]:.2f}m H:{obj.dimensions[1]:.2f}m", (tl[0], y_pos + 15), 
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)

                    # --- [ROS] PUBLICACION ---
                    if ros_enabled:
                        try:
                            msg_final = {
                                "timestamp": time.time(),
                                "radar": msg_radar,
                                "detecciones": msg_ia,
                                "fps": int(fps)
                            }
                            talker.publish(roslibpy.Message({'data': json.dumps(msg_final)}))
                        except Exception as e:
                            error_msg = str(e)
                            if error_msg != ultimo_error:  # solo muestra si el error es nuevo
                                print(f"[ROS] Error enviando datos: {error_msg}")
                                ultimo_error = error_msg

                    # --- C: VISUALIZACION ---
                    # colocar FPS en la parte sup der
                    texto_fps = f"FPS: {int(fps)}"
                    (t_w, t_h), _ = cv2.getTextSize(texto_fps, cv2.FONT_HERSHEY_SIMPLEX, 1, 2)
                    cv2.putText(frame, texto_fps, (w - t_w - 20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                    
                    cv2.imshow("Navegacion ZED 2i", frame)

                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        break
            
    # --- 6. APAGADO Y LIMPIEZA ---
    finally:
            if ros_enabled: ros_client.terminate() # [ROS]
            zed.disable_object_detection()
            zed.disable_positional_tracking()
            zed.close()
            cv2.destroyAllWindows()

if __name__ == "__main__":
    main()