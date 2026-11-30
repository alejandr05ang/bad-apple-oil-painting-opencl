// =============================================================================
//  Proyecto Integrador - Parte I (Interciclo)
//  "Bad Apple al Óleo": la cámara se repinta como un óleo (Kuwahara,
//  pinceladas y relieve) y el video Bad Apple!! decide qué paleta
//  (Gray Tree / La Ciotat) usa cada píxel.
//  Benchmark CPU (cv::Mat) vs GPU (cv::UMat + OpenCL / T-API) y visualización
//  3D con VTK (cv::viz).
//
//  Uso:   ./vision.bin               -> cámara 0
//         ./vision.bin 1             -> cámara 1
//         ./vision.bin video.mp4     -> archivo de video como "cámara"
//         --sin-audio                -> no reproducir la canción
//
//  Teclas (con la ventana "Controles" activa):
//         m       -> modo CPU / GPU / AMBOS
//         espacio -> rotación del cubo on/off
//         q, ESC  -> salir
//  Ventanas VTK: el cubo (resultado, cámara, Bad Apple, Kuwahara) y el panel
//  "Etapas del pipeline" con los 12 pasos intermedios (trackbar "Panel etapas",
//  apagado por defecto).
//  Las métricas de cada frame se guardan en metricas_AAAAMMDD_HHMMSS.csv (un
//  archivo por ejecución, en la carpeta desde donde se lanza: no se sobrescriben)
// =============================================================================
#include <opencv2/opencv.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/viz.hpp>

#include <chrono>
#include <csignal>
#include <ctime>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>

#include "Audio.hpp"
#include "Efecto.hpp"
#include "Metricas.hpp"

using namespace std;
using namespace cv;

#ifndef RUTA_RECURSOS
#define RUTA_RECURSOS "../recursos"
#endif

static const char* VENTANA_CONTROLES = "Controles";

// Ctrl+C, cerrar la terminal o SIGTERM: salir del bucle con normalidad para
// detener el audio (ffplay) y cerrar la cámara, en vez de morir de golpe.
// Un segundo Ctrl+C sale de inmediato (ffplay muere solo: ver Audio.hpp).
static volatile sig_atomic_t salirPedido = 0;
static void pedirSalida(int) {
    if (salirPedido) _exit(130);
    salirPedido = 1;
}
static const char* NOMBRES_MODO[] = {"CPU (cv::Mat)", "GPU (cv::UMat + OpenCL)", "AMBOS (comparativa)"};
static const Size TAM(640, 480);

// Convierte cualquier etapa (Mat o UMat, gris o color) en Mat BGR para la textura
template <typename M>
static void aTextura(const M& src, Mat& dst) {
    if (src.channels() == 1) cvtColor(src, dst, COLOR_GRAY2BGR);
    else                     src.copyTo(dst);
    if (dst.size() != TAM) resize(dst, dst, TAM);
}

// Nombre de la etapa en la esquina superior izquierda de la textura
static void etiquetar(Mat& img, const string& texto, double escala = 0.8) {
    int base = 0, grosor = escala >= 0.7 ? 2 : 1;
    Size t = getTextSize(texto, FONT_HERSHEY_SIMPLEX, escala, grosor, &base);
    rectangle(img, Point(0, 0), Point(t.width + 16, t.height + base + 12), Scalar(0, 0, 0), FILLED);
    putText(img, texto, Point(8, t.height + 6), FONT_HERSHEY_SIMPLEX, escala, Scalar(0, 255, 255), grosor, LINE_AA);
}

// ---------------------------------------------------------------------------
// Panel de ETAPAS: todos los pasos intermedios del pipeline, cada uno como
// textura en un plano WImage3D de una segunda escena VTK (no se usa imshow).
// Las etapas en coma flotante se escalan a [0, 255] solo para verlas.
// ---------------------------------------------------------------------------
static const Size TAM_ETAPA(320, 240);
static const char* NOMBRES_ETAPA[12] = {
    "1. Camara",                  "2. Mascara Bad Apple",     "3. Ruido (bilateral+mediana)",
    "4. Paletas (Reinhard)",      "5. Kuwahara",              "6. Direccion (tensor)",
    "7. Trazos (LIC)",            "8. Color arrastrado (LIC)", "9. Borde (DoG propio)",
    "10. Lapiz (DoG propio)",     "11. Relieve (luz)",        "12. Resultado",
};

template <typename M>
static void etapasAImagenes(const EtapasAcuarela<M>& e, const Mat& camara, vector<Mat>& img) {
    img.resize(12);
    camara.copyTo(img[0]);
    e.alfa1.convertTo(img[1], CV_8U, 255);
    e.manchas.copyTo(img[2]);
    e.color.copyTo(img[3]);
    e.kuwaPeq.convertTo(img[4], CV_8U, 255);
    // Dirección del pincel como color: tono = ángulo θ − 90° (0..180 en HSV de OpenCV)
    Mat tono, hsv;
    e.angulo.convertTo(tono, CV_8U, 180.0 / CV_PI, -90.0);
    merge(vector<Mat>{tono, Mat(tono.size(), CV_8U, Scalar(200)), Mat(tono.size(), CV_8U, Scalar(255))}, hsv);
    cvtColor(hsv, img[5], COLOR_HSV2BGR);
    e.trazos.convertTo(img[6], CV_8U, 100, 128);       // 0 -> gris medio
    e.pincel.convertTo(img[7], CV_8U, 255);
    e.borde.convertTo(img[8], CV_8U, 4 * 255);        // x4 para que se vea (satura)
    e.lapiz.convertTo(img[9], CV_8U, 255);
    e.luz.convertTo(img[10], CV_8U, 600, 128 - 600);   // (luz − 1)·600 + 128: realza el relieve
    e.final.copyTo(img[11]);
    for (int i = 0; i < 12; i++) {
        if (img[i].channels() == 1) cvtColor(img[i], img[i], COLOR_GRAY2BGR);
        resize(img[i], img[i], TAM_ETAPA, 0, 0, INTER_AREA);
        etiquetar(img[i], NOMBRES_ETAPA[i], 0.45);
        flip(img[i], img[i], 1);                       // WImage3D la muestra reflejada
    }
}

// Valor de un trackbar que solo se aplica cuando deja de moverse 300 ms.
// Cada tamaño de kernel nuevo obliga a OpenCL a compilar otro programa para la
// GPU; si se aplicara cada valor intermedio al arrastrar, se compilarían
// decenas de kernels seguidos y el video se congelaría.
struct ValorEstable {
    int valor = -1, candidato = -1;
    chrono::steady_clock::time_point desde;
    int leer(int actual) {
        auto ahora = chrono::steady_clock::now();
        if (actual != candidato) { candidato = actual; desde = ahora; }
        if (valor < 0 || (candidato != valor && ahora - desde >= chrono::milliseconds(300)))
            valor = candidato;
        return valor;
    }
};

static Mat crearPanelAyuda() {
    Mat panel(110, 560, CV_8UC3, Scalar(40, 40, 40));
    putText(panel, "m: modo CPU / GPU / AMBOS", Point(10, 25), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 255, 255), 1);
    putText(panel, "espacio: rotar cubo on/off", Point(10, 55), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 255, 255), 1);
    putText(panel, "q / ESC: salir  (raton en VTK: girar/zoom)", Point(10, 85), FONT_HERSHEY_SIMPLEX, 0.6, Scalar(255, 255, 255), 1);
    return panel;
}

static Mat leerImagen(const string& ruta) {
    Mat img = imread(ruta);
    if (img.empty()) { cerr << "No se pudo leer: " << ruta << endl; exit(-1); }
    return img;
}

int main(int argc, char** argv) {
    signal(SIGINT, pedirSalida);
    signal(SIGTERM, pedirSalida);
    signal(SIGHUP, pedirSalida);
    const string raiz = RUTA_RECURSOS;
    const string rutaBadApple = raiz + "/video/bad-apple.mp4";
    bool conAudio = true;

    // ------------------------------------------------------- Fuente de video
    VideoCapture video;
    bool esArchivo = false;
    string fuente = "0";
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        if (a == "--sin-audio") conAudio = false;
        else fuente = a;
    }
    if (all_of(fuente.begin(), fuente.end(), ::isdigit)) video.open(stoi(fuente));
    else { video.open(fuente); esArchivo = true; }
    if (!video.isOpened()) { cerr << "No se pudo abrir la fuente de video\n"; return -1; }
    video.set(CAP_PROP_FRAME_WIDTH, TAM.width);
    video.set(CAP_PROP_FRAME_HEIGHT, TAM.height);

    // ------------------------------------------------ Bad Apple y paletas
    VideoCapture badApple(rutaBadApple);
    if (!badApple.isOpened()) { cerr << "No se pudo abrir " << rutaBadApple << endl; return -1; }
    const double fpsBA = badApple.get(CAP_PROP_FPS) > 0 ? badApple.get(CAP_PROP_FPS) : 30.0;

    Mat cuadroGris  = leerImagen(raiz + "/cuadros/gray-tree.jpeg");
    Mat cuadroColor = leerImagen(raiz + "/cuadros/little-bay-at-la-ciotat.jpeg");

    // ---------------------------------------------------------------- OpenCL
    if (!ocl::haveOpenCL()) cerr << "AVISO: OpenCL no disponible, el modo GPU usará la CPU\n";
    ocl::setUseOpenCL(true);
    cout << "Dispositivo OpenCL: " << ocl::Device::getDefault().name() << endl;

    // ------------------------------------------------------------- Controles
    ParametrosAcuarela p;
    namedWindow(VENTANA_CONTROLES, WINDOW_AUTOSIZE);
    struct Barra { const char* nombre; int max; int valor; };
    const Barra barras[] = {
        {"Modo 0CPU 1GPU 2AMBOS", 2,  2},
        {"Bilateral d",           31, p.bilateralD},
        {"Pasadas bilateral",     6,  p.pasadasBilateral},
        {"Kernel DoG (n)",        61, p.kernelDoG},
        {"Largo pincelada",       12, p.largoPincelada},
        {"Bordes x10",            60, int(p.fBorde * 10)},
        {"Radio Kuwahara",        12, p.radioKuwahara},
        {"Relieve x10",           40, int(p.fRelieve * 10)},
        {"Lapiz x10",             40, int(p.fLapiz * 10)},
        {"Contraste paletas",     50, int(p.contrasteL)},
        {"Croma color x100",      200, int(p.cromaColor * 100)},
        {"Rotar cubo",            1,  1},
        {"Panel etapas",          1,  0},
    };
    for (const Barra& b : barras) createTrackbar(b.nombre, VENTANA_CONTROLES, nullptr, b.max);
    for (const Barra& b : barras) setTrackbarPos(b.nombre, VENTANA_CONTROLES, b.valor);
    imshow(VENTANA_CONTROLES, crearPanelAyuda());   // solo texto de ayuda (no video)
    auto barra = [](const char* n) { return getTrackbarPos(n, VENTANA_CONTROLES); };
    ValorEstable estableD, estableDoG;   // solo los controles que cambian el tamaño de un kernel

    // ------------------------------------------------------- Escena 3D (VTK)
    // Cubo de 4 caras WImage3D:
    //   frente: resultado | derecha: cámara | atrás: Bad Apple | izquierda: kernel propio DoG
    viz::Viz3d ventana3D("Bad Apple al Oleo - VTK (cv::viz)");
    ventana3D.setBackgroundColor(viz::Color(20, 20, 20), viz::Color(70, 50, 30));
    ventana3D.setWindowSize(Size(1024, 768));

    const double L = 1.0;
    const Size2d tamCara(L, L * 0.75);
    Mat negro(TAM, CV_8UC3, Scalar::all(0));
    viz::WImage3D caraFrente(negro, tamCara), caraDerecha(negro, tamCara),
                  caraAtras(negro, tamCara),  caraIzquierda(negro, tamCara);

    const Affine3d poseFrente   (Vec3d(0,  0,         0), Vec3d( 0,     0,  L / 2));
    const Affine3d poseDerecha  (Vec3d(0,  CV_PI / 2, 0), Vec3d( L / 2, 0,  0));
    const Affine3d poseAtras    (Vec3d(0,  CV_PI,     0), Vec3d( 0,     0, -L / 2));
    const Affine3d poseIzquierda(Vec3d(0, -CV_PI / 2, 0), Vec3d(-L / 2, 0,  0));

    ventana3D.showWidget("frente",    caraFrente,    poseFrente);
    ventana3D.showWidget("derecha",   caraDerecha,   poseDerecha);
    ventana3D.showWidget("atras",     caraAtras,     poseAtras);
    ventana3D.showWidget("izquierda", caraIzquierda, poseIzquierda);

    viz::WText textoMetricas("Iniciando...", Point(10, 10), 15, viz::Color::white());
    ventana3D.showWidget("metricas", textoMetricas);
    ventana3D.setViewerPose(viz::makeCameraPose(Vec3d(0, 0.6, 2.4), Vec3d(0, 0, 0), Vec3d(0, 1, 0)));

    // ------------------------------------------ Panel de etapas (2.ª escena VTK)
    // Cuadrícula 4 x 3 de planos WImage3D, uno por etapa, mirando a la cámara.
    // Se crea la primera vez que se activa el trackbar "Panel etapas" (apagado
    // por defecto: bajar 12 etapas de la GPU en cada frame resta FPS).
    unique_ptr<viz::Viz3d> ventanaEtapas;
    vector<viz::WImage3D> panelesEtapa;
    vector<Mat> imgEtapas;
    auto abrirPanelEtapas = [&]() {
        ventanaEtapas = make_unique<viz::Viz3d>("Etapas del pipeline - VTK (cv::viz)");
        ventanaEtapas->setBackgroundColor(viz::Color(25, 25, 25), viz::Color(25, 25, 25));
        ventanaEtapas->setWindowSize(Size(1280, 760));
        const Size2d tamPanel(1.0, 0.75);
        Mat negroEtapa(TAM_ETAPA, CV_8UC3, Scalar::all(0));
        panelesEtapa.clear();
        panelesEtapa.reserve(12);
        for (int i = 0; i < 12; i++) {
            panelesEtapa.emplace_back(negroEtapa, tamPanel);
            const int col = i % 4, fila = i / 4;
            // (VTK ve la escena reflejada: x e y van invertidos para leerla en orden)
            const Affine3d pose(Vec3d(0, 0, 0), Vec3d((1.5 - col) * 1.08, (fila - 1) * 0.86, 0));
            ventanaEtapas->showWidget("etapa" + to_string(i), panelesEtapa[i], pose);
        }
        ventanaEtapas->setViewerPose(viz::makeCameraPose(Vec3d(0, 0, 5.2), Vec3d(0, 0, 0), Vec3d(0, 1, 0)));
    };

    // ---------------------------------------------------- Estado del pipeline
    RecursosAcuarela<Mat>  recCPU;  EtapasAcuarela<Mat>  etCPU;
    RecursosAcuarela<UMat> recGPU;  EtapasAcuarela<UMat> etGPU;
    recCPU.cargarPaletas(cuadroGris, cuadroColor);
    recGPU.cargarPaletas(cuadroGris, cuadroColor);

    UMat frameGPU, badAppleGPU;
    Mat frame, frameBA, texFinal, texCamara, texBadApple, texKernel;

    MonitorGPU monitorGPU;
    MedidorCPU medidorCPU;
    ReproductorAudio audio;

    char nombreCsv[64];
    time_t ahoraCsv = time(nullptr);
    strftime(nombreCsv, sizeof nombreCsv, "metricas_%Y%m%d_%H%M%S.csv", localtime(&ahoraCsv));
    ofstream csv(nombreCsv);
    cout << "Métricas en: " << nombreCsv << endl;
    csv << "tiempo_s,modo,bilateral_d,pasadas,kernel_dog,ms_cpu,ms_gpu,fps,ram_mb,cpu_pct,gpu_util_pct,gpu_mem_proceso_mb,largo_pincelada,cpu_ms_frame\n";

    using reloj = chrono::steady_clock;
    const auto inicio = reloj::now();
    auto tAnterior = reloj::now();
    double fps = 0, emaCPU = 0, emaGPU = 0;
    const double alfa = 0.1;
    double angulo = 0;
    int modoAnterior = -1;
    long framesProcesados = 0;

    // Sincronización Bad Apple <-> audio: el frame que toca se calcula con el
    // tiempo transcurrido desde que empezó la canción.
    badApple.read(frameBA);
    long idxBA = 1;
    auto inicioBA = reloj::now();
    if (conAudio) audio.iniciar(rutaBadApple);

    // ================================================================= Bucle
    while (!ventana3D.wasStopped() && !salirPedido) {
        video >> frame;
        if (frame.empty()) {
            if (esArchivo) { video.set(CAP_PROP_POS_FRAMES, 0); continue; }
            break;
        }
        if (frame.size() != TAM) resize(frame, frame, TAM);
        if (!esArchivo) flip(frame, frame, 1);   // efecto espejo para la webcam

        // ---- Frame de Bad Apple que corresponde al tiempo actual
        long objetivo = long(chrono::duration<double>(reloj::now() - inicioBA).count() * fpsBA);
        while (idxBA <= objetivo) {
            Mat siguiente;
            if (!badApple.read(siguiente)) {      // terminó: reinicia video y canción
                badApple.set(CAP_PROP_POS_FRAMES, 0);
                badApple.read(siguiente);
                idxBA = 0;
                inicioBA = reloj::now();
                if (conAudio) audio.iniciar(rutaBadApple);
                frameBA = siguiente;
                break;
            }
            frameBA = siguiente;
            idxBA++;
        }

        // ---- Lectura de controles
        int modo           = barra("Modo 0CPU 1GPU 2AMBOS");
        p.bilateralD       = max(1, estableD.leer(barra("Bilateral d")));
        p.pasadasBilateral = max(1, barra("Pasadas bilateral"));
        p.kernelDoG        = hacerImpar(estableDoG.leer(barra("Kernel DoG (n)")), 3);
        p.fBorde           = barra("Bordes x10") / 10.0;
        p.largoPincelada   = barra("Largo pincelada");
        p.radioKuwahara    = max(1, barra("Radio Kuwahara"));
        p.fRelieve         = barra("Relieve x10") / 10.0;
        p.fLapiz           = barra("Lapiz x10") / 10.0;
        p.contrasteL       = barra("Contraste paletas");
        p.cromaColor       = barra("Croma color x100") / 100.0;
        bool rotar         = barra("Rotar cubo") == 1;
        bool verEtapas     = barra("Panel etapas") == 1;

        if (modo != modoAnterior) { emaCPU = emaGPU = 0; modoAnterior = modo; }

        recCPU.actualizar(p, TAM);
        recGPU.actualizar(p, TAM);

        // ---- Pipeline CPU (cv::Mat)
        double msCPU = -1, msGPU = -1;
        if (modo == 0 || modo == 2) {
            ocl::setUseOpenCL(false);
            auto t0 = reloj::now();
            aplicarAcuarela(frame, frameBA, recCPU, p, etCPU);
            msCPU = chrono::duration<double, milli>(reloj::now() - t0).count();
            emaCPU = (emaCPU == 0) ? msCPU : (1 - alfa) * emaCPU + alfa * msCPU;
        }

        // ---- Pipeline GPU (cv::UMat + OpenCL). Incluye subir los dos frames a
        //      la VRAM y ocl::finish() para medir el tiempo real de la GPU.
        if (modo == 1 || modo == 2) {
            ocl::setUseOpenCL(true);
            auto t0 = reloj::now();
            frame.copyTo(frameGPU);
            frameBA.copyTo(badAppleGPU);
            aplicarAcuarela(frameGPU, badAppleGPU, recGPU, p, etGPU);
            ocl::finish();
            msGPU = chrono::duration<double, milli>(reloj::now() - t0).count();
            emaGPU = (emaGPU == 0) ? msGPU : (1 - alfa) * emaGPU + alfa * msGPU;
        }

        // ---- Texturas de las caras del cubo
        aTextura(frame, texCamara);
        aTextura(frameBA, texBadApple);
        // Respuesta del kernel propio DoG sobre la cámara (K * I), con signo:
        // gris = 0 (zona plana), claro = lado claro del borde, oscuro = lado oscuro
        Mat respuesta;
        if (modo == 0) { aTextura(etCPU.final, texFinal); etCPU.respLapiz.convertTo(respuesta, CV_8U, 3, 128); }
        else           { aTextura(etGPU.final, texFinal); etGPU.respLapiz.convertTo(respuesta, CV_8U, 3, 128); }
        aTextura(respuesta, texKernel);
        etiquetar(texFinal,    "Resultado");
        etiquetar(texCamara,   "Camara");
        etiquetar(texBadApple, "Bad Apple original");
        etiquetar(texKernel,   "Kernel propio DoG");
        // WImage3D muestra la textura reflejada vista desde fuera del cubo
        for (Mat* t : {&texFinal, &texCamara, &texBadApple, &texKernel}) flip(*t, *t, 1);
        caraFrente.setImage(texFinal);
        caraDerecha.setImage(texCamara);
        caraAtras.setImage(texBadApple);
        caraIzquierda.setImage(texKernel);

        // ---- Panel de etapas (fuera de la medición de ms: solo visualización)
        if (ventanaEtapas && ventanaEtapas->wasStopped()) {     // la cerraron con la X
            ventanaEtapas.reset();
            setTrackbarPos("Panel etapas", VENTANA_CONTROLES, 0);
            verEtapas = false;
        }
        if (verEtapas && !ventanaEtapas) abrirPanelEtapas();
        if (verEtapas) {
            if (modo == 0) etapasAImagenes(etCPU, frame, imgEtapas);
            else           etapasAImagenes(etGPU, frame, imgEtapas);
            for (int i = 0; i < 12; i++) panelesEtapa[i].setImage(imgEtapas[i]);
        }

        // ---- Rotación del cubo alrededor del eje Y
        if (rotar) angulo += 0.01;
        Affine3d giro(Vec3d(0, angulo, 0), Vec3d(0, 0, 0));
        ventana3D.setWidgetPose("frente",    giro * poseFrente);
        ventana3D.setWidgetPose("derecha",   giro * poseDerecha);
        ventana3D.setWidgetPose("atras",     giro * poseAtras);
        ventana3D.setWidgetPose("izquierda", giro * poseIzquierda);

        // ---- Métricas
        auto ahora = reloj::now();
        double dt = chrono::duration<double>(ahora - tAnterior).count();
        tAnterior = ahora;
        fps = (fps == 0) ? 1.0 / dt : 0.9 * fps + 0.1 * (1.0 / dt);
        double ram = ramProcesoMB();
        double cpu = medidorCPU.porcentaje();
        double cpuMsFrame = medidorCPU.msPorFrame();
        int gpuUtil = monitorGPU.utilizacion, gpuMem = monitorGPU.memoriaProceso;

        char buf[1024], tiempos[256];
        if (modo == 0)      snprintf(tiempos, sizeof tiempos, "CPU: %.2f ms", emaCPU);
        else if (modo == 1) snprintf(tiempos, sizeof tiempos, "GPU (OpenCL): %.2f ms", emaGPU);
        else                snprintf(tiempos, sizeof tiempos, "CPU: %.2f ms  |  GPU (OpenCL): %.2f ms  |  Aceleracion: x%.1f",
                                     emaCPU, emaGPU, emaGPU > 0 ? emaCPU / emaGPU : 0.0);
        snprintf(buf, sizeof buf,
                 "Modo: %s\n%s\nFPS: %.1f   RAM proceso: %.0f MB   CPU proceso: %.0f %% (%.1f ms CPU/frame)\n"
                 "GPU %s: uso %d %%  VRAM proceso %d MB\n"
                 "Bilateral d: %d x%d pasadas   Kernel DoG: %dx%d   Pincelada L: %d",
                 NOMBRES_MODO[modo], tiempos, fps, ram, cpu, cpuMsFrame,
                 ocl::Device::getDefault().name().c_str(), gpuUtil, gpuMem,
                 p.bilateralD, p.pasadasBilateral, p.kernelDoG, p.kernelDoG, p.largoPincelada);
        textoMetricas.setText(buf);

        csv << chrono::duration<double>(ahora - inicio).count() << ',' << modo << ','
            << p.bilateralD << ',' << p.pasadasBilateral << ',' << p.kernelDoG << ','
            << msCPU << ',' << msGPU << ',' << fps << ',' << ram << ',' << cpu << ','
            << gpuUtil << ',' << gpuMem << ',' << p.largoPincelada << ',' << cpuMsFrame << '\n';
        if (++framesProcesados % 30 == 0) csv.flush();   // no perder datos si se cierra a la fuerza

        // ---- Eventos: VTK y ventana de controles
        ventana3D.spinOnce(1, true);
        if (ventanaEtapas) ventanaEtapas->spinOnce(1, true);
        int tecla = waitKey(1);
        if (tecla == 'q' || tecla == 27) break;
        // Cerrar la ventana de controles con la X también termina la aplicación
        // (con el backend GTK, WND_PROP_VISIBLE siempre da -1; AUTOSIZE da -1
        //  solo cuando la ventana ya no existe)
        if (getWindowProperty(VENTANA_CONTROLES, WND_PROP_AUTOSIZE) < 0) break;
        if (tecla == 'm') setTrackbarPos("Modo 0CPU 1GPU 2AMBOS", VENTANA_CONTROLES, (modo + 1) % 3);
        if (tecla == ' ') setTrackbarPos("Rotar cubo", VENTANA_CONTROLES, rotar ? 0 : 1);
    }

    audio.detener();
    video.release();
    destroyAllWindows();
    return 0;
}
