pub mod args;
pub mod image_dec;
pub mod ktx_enc;
pub mod pipeline;

use args::{Command, parse_args, print_usage};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let cmd = match parse_args(&args) {
        Ok(c) => c,
        Err(e) => {
            eprintln!("Error: {e}");
            std::process::exit(1);
        }
    };

    let res = match cmd {
        Command::Help => {
            print_usage();
            Ok(())
        }
        Command::Version => {
            println!("below 0.1.0 (pure Rust)");
            Ok(())
        }
        Command::Info { input } => pipeline::cmd_info(&input),
        Command::Pack {
            input,
            output,
            suffix,
            simplify,
            target_polygons,
            scale,
            codec,
            preset,
            encode_ktx2,
            ktx2_quality,
            max_texture,
            threads,
        } => pipeline::cmd_pack(
            &input,
            output,
            &suffix,
            simplify,
            target_polygons,
            scale,
            codec,
            preset,
            encode_ktx2,
            ktx2_quality,
            max_texture,
            threads,
        ),
        Command::Tile {
            input,
            output,
            codec,
            preset,
            max_leaf_tris,
            branch_factor,
            texture_mode,
            encode_ktx2,
            ktx2_quality,
            threads,
        } => pipeline::cmd_tile(
            &input,
            output,
            codec,
            preset,
            max_leaf_tris,
            branch_factor,
            texture_mode,
            encode_ktx2,
            ktx2_quality,
            threads,
        ),
        Command::Untile {
            input,
            output,
            max_depth,
            max_error,
            weld,
            weld_tolerance,
            target_polygons,
            codec,
            preset,
            threads,
        } => pipeline::cmd_untile(
            &input,
            output,
            max_depth,
            max_error,
            weld,
            weld_tolerance,
            target_polygons,
            codec,
            preset,
            threads,
        ),
    };

    if let Err(e) = res {
        eprintln!("Error: {e}");
        std::process::exit(1);
    }
}
