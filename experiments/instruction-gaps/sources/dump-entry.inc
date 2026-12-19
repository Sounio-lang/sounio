    let dump_path = hal_getenv_ptr("SOUNIO_DUMP_PATH")
    if dump_path != 0 {
        let table = heap_alloc(262144) as i64
        if !qwen3_fill_rope_table(table, 512, 128, 1000000.0) { return 2 }
        let file = out_open_append(dump_path)
        if !out_write_flush(&file, table, 262144) { return 3 }
        out_close(&file)
        return 0
    }
