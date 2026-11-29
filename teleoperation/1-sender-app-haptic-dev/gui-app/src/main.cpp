#include <cstdio>
#include <exception>

#include "Application.hpp"

int main(int argc, char **argv)
{
    try
    {
        Application app(argc, argv);
        return app.run();
    }
    catch (const std::exception &e)
    {
        std::fprintf(stderr, "Fatal: %s\n", e.what());
        return 1;
    }
}
