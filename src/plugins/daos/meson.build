# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

daos_sources = [
    'daos_backend.cpp',
    'daos_backend.h',
    'daos_client.cpp',
    'daos_client.h',
    'daos_plugin.cpp',
]

daos_cpp_args = []
# GPU memory (VRAM_SEG) needs dfs_read_gpu/dfs_write_gpu with a completion event
if cpp.compiles('''#include <daos_fs.h>
int f(dfs_t *d, dfs_obj_t *o, d_sg_list_t *s, daos_size_t *r, daos_mem_attr_t *m, daos_event_t *e)
{ return dfs_read_gpu(d, o, s, 0, r, m, e) + dfs_write_gpu(d, o, s, 0, m, e); }''',
                dependencies: [daos_dfs_dep, daos_client_dep], name: 'DFS GPU direct API')
    daos_cpp_args += ['-DNIXL_DAOS_HAVE_GPU']
endif

daos_deps = [
    nixl_infra,
    nixl_common_dep,
    thread_dep,
    daos_dfs_dep,
    daos_client_dep,
]

if 'DAOS' in static_plugins
    daos_backend_lib = static_library(
        'DAOS',
        daos_sources,
        dependencies: daos_deps,
        cpp_args: daos_cpp_args,
        include_directories: [nixl_inc_dirs, utils_inc_dirs],
        install: false,
        name_prefix: 'libplugin_')
    daos_backend_interface = declare_dependency(link_whole: daos_backend_lib)
else
    daos_backend_lib = shared_library(
        'DAOS',
        daos_sources,
        dependencies: daos_deps,
        cpp_args: ['-fPIC'] + daos_cpp_args,
        include_directories: [nixl_inc_dirs, utils_inc_dirs],
        install: true,
        name_prefix: 'libplugin_',
        install_dir: plugin_install_dir,
        install_rpath: '$ORIGIN/..')
    daos_backend_interface = declare_dependency(link_with: daos_backend_lib)

    if get_option('buildtype') == 'debug'
        run_command(
            'sh', '-c',
            'echo "DAOS=' + daos_backend_lib.full_path() + '" >> ' + plugin_build_dir + '/pluginlist',
            check: true)
    endif
endif
