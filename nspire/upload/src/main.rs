//! Tiny TI-Nspire file tool on libnspire (as used by n-link):
//!   nspire-put ls /some/dir
//!   nspire-put put local.tns /dest/dir
//!   nspire-put info
use libnspire::{dir::EntryType, PID, PID_CX2, VID};
use std::{env, fs, process::exit};

fn device() -> libnspire::Handle<rusb::GlobalContext> {
    let dev = rusb::devices().expect("USB").iter().find(|d| {
        d.device_descriptor()
            .map(|desc| desc.vendor_id() == VID && matches!(desc.product_id(), PID | PID_CX2))
            .unwrap_or(false)
    });
    match dev {
        Some(d) => libnspire::Handle::new(d.open().expect("open device")).expect("handshake"),
        None => {
            eprintln!("no TI-Nspire found");
            exit(1)
        }
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("ls") => {
            let path = args.get(2).map(String::as_str).unwrap_or("/");
            for e in device().list_dir(path).expect("list").iter() {
                let dir = if e.entry_type() == EntryType::Directory { "/" } else { "" };
                println!("{}{}", e.name().to_str().unwrap_or("?"), dir);
            }
        }
        Some("put") if args.len() == 4 => {
            let data = fs::read(&args[2]).expect("read file");
            let name = std::path::Path::new(&args[2]).file_name().unwrap().to_string_lossy();
            let dest = format!("{}/{}", args[3].trim_end_matches('/'), name);
            device().write_file(&dest, &data, &mut |_| {}).expect("upload");
            println!("uploaded {} bytes to {}", data.len(), dest);
        }
        Some("info") => println!("{:?}", device().info().expect("info")),
        _ => eprintln!("usage: nspire-put ls DIR | put FILE DESTDIR | info"),
    }
}
