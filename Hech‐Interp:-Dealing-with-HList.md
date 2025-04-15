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

But this is bogus, because we could just impose `1 <= numAttnLayers`. From this, us humans can infer that the list will never be nonempty. So, the deeper reason is: `HReplicateR` is non-injective, which prevents effective compiler inference.
```haskell
type family HReplicateR (n :: Nat) (e :: Type) :: [Type] where
  HReplicateR 0 _ = '[]
  HReplicateR n e = e ': HReplicateR (n - 1) e
```