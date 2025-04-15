There's something real odd about [`CachedModel.hs`](https://github.com/BlastWind/hech-interp/blob/master/src/GPT2/CachedModel.hs). You might wonder: Is there a reason that HList-interfacing function comes from typeclasses?

For example, to give `transformerLM` the ability to use `hTail`, we had to write a `HTail` typeclass and require it as a constraint:
```haskell
-- HTail typeclass
class HTail (xs :: [Type]) (ys :: [Type]) | xs -> ys where
  hTail :: HList xs -> HList ys

instance HTail (a ': as) as where
  hTail (_ `HCons` xs) = xs

-- The constraint required by `transformerLM`
    HTail
      ( HReplicateR
          (1 + numAttnLayers)
          (...) -- abbrev
      )
      ( HReplicateR
          numAttnLayers
          (...) -- abbrev
      )
```

But, what's preventing us from just writing:
```haskell
hTail :: HList (x ': xs) -> HList xs
hTail (_ `HCons` xs) = xs
```
and then directly using it?

The promising but false reason: We don't know how many elements will show up. Then, because the HList we are calling `hTail` on could be `HNil` or some `HCons`, we have to delegate this check to `transformerLM`'s caller.

But this is bogus, because we could just impose `1 <= numAttnLayers`. With this constraint, us humans can infer that the list will always be nonempty, however, the compiler still can't. The reason to this is: `HReplicateR` is non-injective, which prevents effective compiler inference.
```haskell
type family HReplicateR (n :: Nat) (e :: Type) :: [Type] where
  HReplicateR 0 _ = '[]
  HReplicateR n e = e ': HReplicateR (n - 1) e
```

This type family is non-injective. `HReplicateR 0 Int = '[] = HReplicateR 0 Bool`, but, `Int != Bool`. The consequence is that if you are given a `HList (HReplicateR n a)`, you can't pattern match it. And hence, you can't call `hmap`, or `hTail`, or any of these HList-interfacing functions with a `HList` that is created with `HReplicateR`. You can only call them with concrete-lengthed HLists.

In other words, while you can write
```haskell
hTail :: HList (x ': xs) -> HList xs
hTail (_ `HCons` xs) = xs
```
you can't write
```haskell
hTail :: HList (HReplicateR (1 + n) a) -> HList (HReplicateR n a)
hTail = _ -- can't pattern match!
```

Hence, we put things into a typeclass that doesn't have any notion of `HReplicateR`. When the `HReplicate n a` is eventually instantiated by a caller, it evaluates to a concrete HList that can interface with `HTail`. If `n == 0`, things are rejected because there is no `instance HTail '[] ys` (there shouldn't be!)

```haskell
class HTail (xs :: [Type]) (ys :: [Type]) | xs -> ys where
  hTail :: HList xs -> HList ys

instance HTail (a ': as) as where
  hTail (_ `HCons` xs) = xs
```




## Things we can do to circumvent
1. `HReplicateR` seems injective in the `n` parameter though. Would [that](https://downloads.haskell.org/ghc/latest/docs/users_guide/exts/type_families.html#injective-type-families) just fix everything? 
2. A HList created using HReplicateR is no longer interesting, as it is a homogeneous list. Looking around both HaskTorch and the GPT2 code that heck-interp was based on — it appears that most HList we deal with are actually homogeneous. Should we just opt to a Vec?