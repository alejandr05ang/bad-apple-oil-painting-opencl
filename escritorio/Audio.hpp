// =============================================================================
//  Audio.hpp - Reproduce el audio de Bad Apple con ffplay en un proceso aparte
//  (OpenCV no reproduce audio). El video de la máscara se sincroniza con el
//  reloj desde que se inició el audio.
//
//  Dos cuidados con el proceso hijo:
//   - Muere junto con vision.bin, aunque esta termine de golpe (fallo, kill -9,
//     cerrar la terminal): prctl(PR_SET_PDEATHSIG) le pide al kernel que le
//     envíe SIGTERM cuando muera su padre. Si no, la canción seguiría sonando.
//   - No hereda los descriptores abiertos del padre (cámara /dev/video0, CSV...):
//     se cierran todos desde el 3 antes de ejecutar ffplay.
//  Entre fork() y exec() solo se usan llamadas seguras en un proceso con hilos.
// =============================================================================
#pragma once

#include <csignal>
#include <cstdlib>
#include <string>
#include <sys/prctl.h>
#include <sys/syscall.h>
#include <sys/wait.h>
#include <unistd.h>

class ReproductorAudio {
    pid_t pid = -1;

    // Ruta completa de un programa buscándolo en el PATH (antes del fork)
    static std::string buscarEnPath(const std::string& programa) {
        const char* path = std::getenv("PATH");
        std::string dirs = path ? path : "/usr/bin:/bin";
        size_t ini = 0;
        while (ini <= dirs.size()) {
            size_t fin = dirs.find(':', ini);
            if (fin == std::string::npos) fin = dirs.size();
            std::string ruta = dirs.substr(ini, fin - ini) + "/" + programa;
            if (access(ruta.c_str(), X_OK) == 0) return ruta;
            ini = fin + 1;
        }
        return "";
    }

public:
    bool iniciar(const std::string& rutaAudio) {
        detener();
        static const std::string ffplay = buscarEnPath("ffplay");
        if (ffplay.empty()) return false;
        const char* args[] = {"ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet",
                              rutaAudio.c_str(), nullptr};
        const pid_t padre = getpid();
        pid = fork();
        if (pid == 0) {                                   // ---- proceso hijo
            prctl(PR_SET_PDEATHSIG, SIGTERM);             // morir con el padre
            if (getppid() != padre) _exit(1);             // el padre ya murió
            syscall(SYS_close_range, 3u, ~0u, 0u);        // no heredar cámara, CSV...
            execv(ffplay.c_str(), const_cast<char* const*>(args));
            _exit(127);                                   // exec falló
        }
        if (pid < 0) { pid = -1; return false; }
        return true;
    }

    void detener() {
        if (pid > 0) {
            kill(pid, SIGTERM);
            waitpid(pid, nullptr, 0);
            pid = -1;
        }
    }
    ~ReproductorAudio() { detener(); }
};
