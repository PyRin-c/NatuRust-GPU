use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use naturust::{Point, Points, VertexMap, VertexMapOptions};

struct Counting;

thread_local! {
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        ALLOCATIONS.with(|n| n.set(n.get() + 1));
        System.realloc(ptr, layout, new_size)
    }
}

#[global_allocator]
static GLOBAL: Counting = Counting;

fn allocations_during(f: impl FnOnce()) -> usize {
    let before = ALLOCATIONS.with(Cell::get);
    f();
    ALLOCATIONS.with(Cell::get) - before
}

#[test]
fn apply_does_not_allocate() {
    let rest = Points::from(std::array::from_fn(|k| {
        let k = k as f64;
        [
            0.08 + 0.011 * (k % 5.0),
            -0.03,
            0.06 + 0.013 * (k / 5.0).floor(),
        ]
    }));
    let tip = rest[Point::N3];
    let vertices: Vec<[f64; 3]> = (0..1000)
        .map(|i| {
            let t = i as f64 * 0.37;
            [tip[0] + 0.04 * t.sin(), tip[1] + 0.04 * t.cos(), tip[2]]
        })
        .collect();
    let map = VertexMap::new(&vertices, tip, &rest, VertexMapOptions::default()).unwrap();
    let displacement = Points::from([[0.001, 0.002, 0.003]; 19]);
    let r = [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
    let mut out = vec![[0.0; 3]; vertices.len()];

    let n = allocations_during(|| {
        map.apply(&displacement, None, &mut out).unwrap();
        map.apply(&displacement, Some(&r), &mut out).unwrap();
    });
    assert_eq!(n, 0);
    assert!(out.iter().any(|v| *v != [0.0; 3]));
}
