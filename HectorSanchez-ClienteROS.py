import roslibpy
import json
import time
import os

# valor para refresh visual
frecuencia_impresion = 10 
contador = 0

def callback(mensaje):
    global contador
    contador += 1
    
    if contador % frecuencia_impresion != 0:
        return

    data = json.loads(mensaje['data'])
    
    # limpiar pantalla
    os.system('cls' if os.name == 'nt' else 'clear')
    
    print(f"=== MONITOR ZED | FPS: {data['fps']} | Total Detecciones: {len(data['detecciones'])} ===")
    
    # radar con coordenadas
    print(f"{'ZONA':<10} | {'DIST.':<7} | {'POSICIÓN (x, y)':<15} | {'ESTADO'}")
    print("-" * 65)
    
    for zona, info in data['radar'].items():
        dist = info['distancia']
        pos = f"{info['pos'][0]},{info['pos'][1]}"
        estado = info['estado'].upper()
        
        print(f"{zona:<10} | {dist:6.2f}m | {pos:<15} | {estado}")
    
    # objetos IA
    print("-" * 65)
    print("Detecciones IA (Tipo | Dist | Px(Ancho,Alto) | Metros(Ancho,Alto)):")
    for obj in data['detecciones']:
        size_px = f"{obj['size_px'][0]}x{obj['size_px'][1]}"
        dim_m = f"{obj['dim_m'][0]:.2f}m,{obj['dim_m'][1]:.2f}m"
        
        print(f" > {obj['tipo']:<10} | {obj['distancia']:5.2f}m | Px: {size_px:<8} | Metros: {dim_m}")

def main():
    client = roslibpy.Ros(host='localhost', port=9090)
    client.run()
    listener = roslibpy.Topic(client, '/zed_perception/data', 'std_msgs/String')
    listener.subscribe(callback)

    print("Escuchando mensajes de la ZED...")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        client.terminate()

if __name__ == "__main__":
    main()